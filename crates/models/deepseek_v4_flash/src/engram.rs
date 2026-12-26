#![forbid(unsafe_code)]

//! NVMe-streamed `IQ4_NL` Engram store (`per_layer_token_embd.weight`),
//! `QD = 16` per-worker-`fd` `F_NOCACHE` `pread` pool, bounded host-RAM
//! compressed `144 B` Clock-LRU cache, and non-blocking token-/chunk-ahead
//! async prefetcher.

use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use blocks::engram::{
    EngramCacheStats, EngramError, EngramHistoryPolicy, EngramNgramHasher, EngramNgramModuleSpec,
    EngramRowKey, RawEngramClockCache, RawEngramRowSource, IQ4_NL_BLOCK_BYTES, IQ4_NL_BLOCK_VALUES,
};

use crate::config::DeepSeekV4EngramConfig;

/// Default persistent NVMe `pread` worker count (`QD = 16`, one independent
/// `O_RDONLY + F_NOCACHE + F_RDAHEAD = 0` file descriptor per worker).
pub const DEFAULT_ENGRAM_PREAD_THREADS: usize = 16;

/// Default host-RAM Clock-LRU byte budget for compressed `144 B` `IQ4_NL` rows (`256 MiB`).
pub const DEFAULT_ENGRAM_CACHE_BYTES: usize = 256 * 1024 * 1024;

/// Sentinel token ID pushed into per-sequence Engram rolling history for image
/// (embedding) positions, matching `llama.cpp`'s `DSV41_ENGRAM_DEAD = -1`.
///
/// Any n-gram shift encountering [`ENGRAM_DEAD_TOKEN`] is blocked to `pad_cid`
/// and cascades across all longer shifts under [`EngramHistoryPolicy::CascadeBlocked`].
pub const ENGRAM_DEAD_TOKEN: i32 = -1;

/// Minimum unique cache misses before fanning out across the `QD = 16` pool.
const MIN_PARALLEL_PREAD_MISSES: usize = 4;

/// Background async prefetch coordinator threads.
const DEFAULT_PREFETCH_WORKERS: usize = 2;

/// Descriptor for the external NVMe `per_layer_token_embd.weight` `IQ4_NL` tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalEngramTensor {
    /// Backing GGUF file path (`Engram-IQ4_NL.gguf` or backbone shard containing PLE).
    pub path: PathBuf,
    /// Absolute byte offset of tensor row `0` inside `path`.
    pub file_offset: u64,
    /// Total rows in `per_layer_token_embd.weight` (`ne[1]`).
    pub total_rows: u64,
    /// Per-head element width (`ne[0]`, canonical `256`).
    pub head_dim: usize,
    /// Encoded byte width per row (`(head_dim / 32) * 18`, canonical `144 B`).
    pub row_bytes: usize,
}

/// Per-batch cache/I/O counters reported by [`NvmeIq4NlEngramStore::gather_raw_rows_into`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct EngramBatchStats {
    pub lookups: usize,
    pub hits: usize,
    pub misses: usize,
    pub unique_disk_reads: usize,
}

/// Errors returned by `IQ4_NL` NVMe Engram opening, hashing, reading, or caching.
#[derive(Debug)]
pub enum EngramStoreError {
    /// Underlying `blocks::engram` error.
    Blocks(EngramError),
    /// Filesystem or `pread` error.
    Io { path: PathBuf, reason: String },
    /// Backing file shorter than `file_offset + total_rows * row_bytes`.
    FileTooShort {
        path: PathBuf,
        expected_end: u64,
        file_len: u64,
    },
    /// Invalid geometry or slot index.
    InvalidParameter(String),
    /// Output buffer length mismatch.
    LengthMismatch { expected: usize, actual: usize },
    /// Requested row index out of range.
    RowOutOfBounds { row: u64, total_rows: u64 },
}

impl From<EngramError> for EngramStoreError {
    fn from(err: EngramError) -> Self {
        Self::Blocks(err)
    }
}

impl fmt::Display for EngramStoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Blocks(err) => fmt::Display::fmt(err, f),
            Self::Io { path, reason } => write!(f, "{}: {reason}", path.display()),
            Self::FileTooShort {
                path,
                expected_end,
                file_len,
            } => write!(
                f,
                "{}: file length {file_len} < required Engram end offset {expected_end}",
                path.display()
            ),
            Self::InvalidParameter(msg) => write!(f, "invalid Engram parameter: {msg}"),
            Self::LengthMismatch { expected, actual } => {
                write!(
                    f,
                    "Engram buffer length mismatch: expected {expected}, got {actual}"
                )
            }
            Self::RowOutOfBounds { row, total_rows } => {
                write!(f, "Engram row {row} out of bounds 0..{total_rows}")
            }
        }
    }
}

impl std::error::Error for EngramStoreError {}

// ---------------------------------------------------------------------------
// Per-Worker-FD `QD = 16` `F_NOCACHE` `pread` Pool
// ---------------------------------------------------------------------------

struct PreadBatchJob {
    row_ids: Vec<u64>,
    file_offset: u64,
    row_bytes: usize,
    total_rows: u64,
    next_index: AtomicUsize,
    remaining: Mutex<usize>,
    done_cv: Condvar,
    results: Mutex<Vec<u8>>,
    first_error: Mutex<Option<String>>,
}

struct PreadQueueState {
    queue: VecDeque<Arc<PreadBatchJob>>,
    closed: bool,
}

struct PreadPoolShared {
    state: Mutex<PreadQueueState>,
    cv: Condvar,
}

struct PerWorkerFdPreadPool {
    path: PathBuf,
    shared: Arc<PreadPoolShared>,
    workers: Vec<JoinHandle<()>>,
}

impl PerWorkerFdPreadPool {
    fn open(path: &Path, num_workers: usize) -> Result<Self, EngramStoreError> {
        let count = num_workers.max(1);
        let mut fds = Vec::with_capacity(count);
        for _ in 0..count {
            let file =
                crate::mmap::open_nocache_readonly(path).map_err(|err| EngramStoreError::Io {
                    path: path.to_path_buf(),
                    reason: err.to_string(),
                })?;
            fds.push(file);
        }

        let shared = Arc::new(PreadPoolShared {
            state: Mutex::new(PreadQueueState {
                queue: VecDeque::new(),
                closed: false,
            }),
            cv: Condvar::new(),
        });

        let mut workers = Vec::with_capacity(count);
        for (worker_idx, file) in fds.into_iter().enumerate() {
            let shared_ref = Arc::clone(&shared);
            let handle = std::thread::Builder::new()
                .name(format!("dsv4-engram-io-{worker_idx}"))
                .spawn(move || worker_loop(file, shared_ref))
                .map_err(|err| EngramStoreError::Io {
                    path: path.to_path_buf(),
                    reason: format!("failed to spawn Engram pread worker: {err}"),
                })?;
            workers.push(handle);
        }

        Ok(Self {
            path: path.to_path_buf(),
            shared,
            workers,
        })
    }

    fn read_rows_batch(
        &self,
        row_ids: &[u64],
        file_offset: u64,
        row_bytes: usize,
        total_rows: u64,
    ) -> Result<Vec<u8>, EngramStoreError> {
        if row_ids.is_empty() {
            return Ok(Vec::new());
        }
        for &row in row_ids {
            if row >= total_rows {
                return Err(EngramStoreError::RowOutOfBounds { row, total_rows });
            }
        }
        let total_bytes = row_ids.len().checked_mul(row_bytes).ok_or_else(|| {
            EngramStoreError::InvalidParameter("pread batch byte overflow".into())
        })?;
        let job = Arc::new(PreadBatchJob {
            row_ids: row_ids.to_vec(),
            file_offset,
            row_bytes,
            total_rows,
            next_index: AtomicUsize::new(0),
            remaining: Mutex::new(row_ids.len()),
            done_cv: Condvar::new(),
            results: Mutex::new(vec![0u8; total_bytes]),
            first_error: Mutex::new(None),
        });

        {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            let wake_count = row_ids.len().min(self.workers.len());
            for _ in 0..wake_count {
                state.queue.push_back(Arc::clone(&job));
            }
        }
        self.shared.cv.notify_all();

        let mut rem = job.remaining.lock().unwrap_or_else(|e| e.into_inner());
        while *rem > 0 {
            rem = job.done_cv.wait(rem).unwrap_or_else(|e| e.into_inner());
        }

        if let Some(msg) = job
            .first_error
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            return Err(EngramStoreError::Io {
                path: self.path.clone(),
                reason: msg,
            });
        }

        let mut data = job.results.lock().unwrap_or_else(|e| e.into_inner());
        Ok(std::mem::take(&mut *data))
    }

    fn worker_count(&self) -> usize {
        self.workers.len()
    }
}

impl Drop for PerWorkerFdPreadPool {
    fn drop(&mut self) {
        {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            state.closed = true;
        }
        self.shared.cv.notify_all();
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

fn worker_loop(file: File, shared: Arc<PreadPoolShared>) {
    let mut local_buf = Vec::new();
    loop {
        let job = {
            let mut state = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(job) = state.queue.pop_front() {
                    break job;
                }
                if state.closed {
                    return;
                }
                state = shared.cv.wait(state).unwrap_or_else(|e| e.into_inner());
            }
        };

        if local_buf.len() < job.row_bytes {
            local_buf.resize(job.row_bytes, 0);
        }
        let scratch = &mut local_buf[..job.row_bytes];

        loop {
            let idx = job.next_index.fetch_add(1, Ordering::Relaxed);
            if idx >= job.row_ids.len() {
                break;
            }
            let row = job.row_ids[idx];
            let byte_off = job
                .file_offset
                .saturating_add(row.saturating_mul(job.row_bytes as u64));
            let res = if row >= job.total_rows {
                Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("row {row} out of bounds 0..{}", job.total_rows),
                ))
            } else {
                crate::mmap::pread_exact_at(&file, byte_off, scratch)
            };

            match res {
                Ok(()) => {
                    let mut out = job.results.lock().unwrap_or_else(|e| e.into_inner());
                    let start = idx * job.row_bytes;
                    out[start..start + job.row_bytes].copy_from_slice(scratch);
                }
                Err(err) => {
                    let mut e = job.first_error.lock().unwrap_or_else(|e| e.into_inner());
                    if e.is_none() {
                        *e = Some(err.to_string());
                    }
                }
            }

            let mut rem = job.remaining.lock().unwrap_or_else(|e| e.into_inner());
            *rem -= 1;
            if *rem == 0 {
                job.done_cv.notify_all();
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Async Prefetch Handle
// ---------------------------------------------------------------------------

struct PrefetchState {
    done: Mutex<bool>,
    cv: Condvar,
    result: Mutex<Option<Result<EngramBatchStats, String>>>,
}

/// Handle returned by [`NvmeIq4NlEngramStore::prefetch_tokens`].
pub struct EngramPrefetchTicket {
    state: Arc<PrefetchState>,
}

impl EngramPrefetchTicket {
    /// Block until the background prefetch completes and return batch statistics.
    pub fn wait(self) -> Result<EngramBatchStats, EngramStoreError> {
        let mut done = self.state.done.lock().unwrap_or_else(|e| e.into_inner());
        while !*done {
            done = self.state.cv.wait(done).unwrap_or_else(|e| e.into_inner());
        }
        let res = self
            .state
            .result
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        match res {
            Some(Ok(stats)) => Ok(stats),
            Some(Err(reason)) => Err(EngramStoreError::Io {
                path: PathBuf::new(),
                reason,
            }),
            None => Ok(EngramBatchStats::default()),
        }
    }

    /// Non-blocking check for whether the prefetch has completed.
    pub fn is_done(&self) -> bool {
        *self.state.done.lock().unwrap_or_else(|e| e.into_inner())
    }
}

struct PrefetchTask {
    tokens: Vec<u32>,
    history: Vec<i32>,
    state: Arc<PrefetchState>,
}

struct PrefetchQueueState {
    tasks: VecDeque<PrefetchTask>,
    closed: bool,
}

struct PrefetchQueue {
    state: Mutex<PrefetchQueueState>,
    cv: Condvar,
}

// ---------------------------------------------------------------------------
// NVMe IQ4_NL Engram Store
// ---------------------------------------------------------------------------

struct StoreInner {
    tensor: ExternalEngramTensor,
    config: DeepSeekV4EngramConfig,
    hasher: EngramNgramHasher,
    direct_fd: File,
    pool: PerWorkerFdPreadPool,
    cache: Mutex<RawEngramClockCache>,
}

impl StoreInner {
    fn read_single_row_raw(&self, row: u64, dst: &mut [u8]) -> Result<(), EngramStoreError> {
        if dst.len() != self.tensor.row_bytes {
            return Err(EngramStoreError::LengthMismatch {
                expected: self.tensor.row_bytes,
                actual: dst.len(),
            });
        }
        if row >= self.tensor.total_rows {
            return Err(EngramStoreError::RowOutOfBounds {
                row,
                total_rows: self.tensor.total_rows,
            });
        }
        let byte_off = self
            .tensor
            .file_offset
            .checked_add(row.saturating_mul(self.tensor.row_bytes as u64))
            .ok_or_else(|| EngramStoreError::InvalidParameter("row byte offset overflow".into()))?;
        crate::mmap::pread_exact_at(&self.direct_fd, byte_off, dst).map_err(|err| {
            EngramStoreError::Io {
                path: self.tensor.path.clone(),
                reason: err.to_string(),
            }
        })
    }

    fn hash_slot_i32(
        &self,
        ple_slot: usize,
        tokens: &[i32],
        history: &[i32],
    ) -> Result<(Vec<u64>, Vec<u8>), EngramStoreError> {
        let hist_len = history.len().min(self.hasher.history_len());
        let hist_tail = &history[history.len().saturating_sub(hist_len)..];
        let mut combined = Vec::with_capacity(hist_len + tokens.len());
        combined.extend_from_slice(hist_tail);
        combined.extend_from_slice(tokens);
        let n_heads = self.hasher.num_heads();
        let mut row_ids = vec![0u64; tokens.len() * n_heads];
        let mut valid = vec![0u8; tokens.len() * n_heads];
        self.hasher.hash_tokens(
            ple_slot,
            &combined,
            hist_len,
            combined.len(),
            &mut row_ids,
            &mut valid,
        )?;
        Ok((row_ids, valid))
    }

    fn hash_slot(
        &self,
        ple_slot: usize,
        tokens: &[u32],
        history: &[i32],
    ) -> Result<(Vec<u64>, Vec<u8>), EngramStoreError> {
        let tokens_i32: Vec<i32> = tokens
            .iter()
            .map(|&tok| i32::try_from(tok).unwrap_or(ENGRAM_DEAD_TOKEN))
            .collect();
        self.hash_slot_i32(ple_slot, &tokens_i32, history)
    }

    fn warm_rows(&self, unique_rows: &[u64]) -> Result<EngramBatchStats, EngramStoreError> {
        if unique_rows.is_empty() {
            return Ok(EngramBatchStats::default());
        }
        let mut misses = Vec::new();
        let mut hits = 0usize;
        {
            let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            for &row in unique_rows {
                let key = EngramRowKey {
                    module: 0,
                    row_id: row,
                };
                if cache.get(key).is_some() {
                    hits += 1;
                } else {
                    misses.push(row);
                }
            }
        }
        if misses.is_empty() {
            return Ok(EngramBatchStats {
                lookups: unique_rows.len(),
                hits,
                misses: 0,
                unique_disk_reads: 0,
            });
        }
        let fetched = if misses.len() >= MIN_PARALLEL_PREAD_MISSES {
            self.pool.read_rows_batch(
                &misses,
                self.tensor.file_offset,
                self.tensor.row_bytes,
                self.tensor.total_rows,
            )?
        } else {
            let mut buf = vec![0u8; misses.len() * self.tensor.row_bytes];
            for (i, &row) in misses.iter().enumerate() {
                let off = i * self.tensor.row_bytes;
                self.read_single_row_raw(row, &mut buf[off..off + self.tensor.row_bytes])?;
            }
            buf
        };
        {
            let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            for (i, &row) in misses.iter().enumerate() {
                let off = i * self.tensor.row_bytes;
                let key = EngramRowKey {
                    module: 0,
                    row_id: row,
                };
                cache.insert(key, &fetched[off..off + self.tensor.row_bytes])?;
            }
        }
        Ok(EngramBatchStats {
            lookups: unique_rows.len(),
            hits,
            misses: misses.len(),
            unique_disk_reads: misses.len(),
        })
    }

    fn gather_raw_rows_i32_into(
        &self,
        ple_slot: usize,
        tokens: &[i32],
        history: &[i32],
        dst_raw_bytes: &mut [u8],
        keep_out: Option<&mut [f32]>,
    ) -> Result<EngramBatchStats, EngramStoreError> {
        let n_heads = self.hasher.num_heads();
        let row_bytes = self.tensor.row_bytes;
        let tok_row_bytes = n_heads.checked_mul(row_bytes).ok_or_else(|| {
            EngramStoreError::InvalidParameter("Engram token row byte overflow".into())
        })?;
        let expected_bytes = tokens.len().checked_mul(tok_row_bytes).ok_or_else(|| {
            EngramStoreError::InvalidParameter("Engram output byte overflow".into())
        })?;
        if dst_raw_bytes.len() != expected_bytes {
            return Err(EngramStoreError::LengthMismatch {
                expected: expected_bytes,
                actual: dst_raw_bytes.len(),
            });
        }
        if let Some(ref keep) = keep_out {
            if keep.len() != tokens.len() {
                return Err(EngramStoreError::LengthMismatch {
                    expected: tokens.len(),
                    actual: keep.len(),
                });
            }
        }
        if tokens.is_empty() {
            return Ok(EngramBatchStats::default());
        }

        let (row_ids, valid) = self.hash_slot_i32(ple_slot, tokens, history)?;
        if let Some(keep) = keep_out {
            for (t, slot) in keep.iter_mut().enumerate() {
                *slot = if valid[t * n_heads] != 0 { 1.0 } else { 0.0 };
            }
        }

        let mut miss_positions: Vec<(usize, u64)> = Vec::new();
        let mut unique_miss_idx: HashMap<u64, usize> = HashMap::new();
        let mut unique_misses: Vec<u64> = Vec::new();
        let mut hits = 0usize;

        {
            let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            for (t, tok_dst) in dst_raw_bytes.chunks_exact_mut(tok_row_bytes).enumerate() {
                if valid[t * n_heads] == 0 {
                    // Dead / image positions receive `engram_keep = 0.0` and skip
                    // cache lookups and NVMe reads; zero-filled IQ4_NL blocks unpack to 0.0f.
                    tok_dst.fill(0);
                    continue;
                }
                for (h_idx, dst) in tok_dst.chunks_exact_mut(row_bytes).enumerate() {
                    let pos = t * n_heads + h_idx;
                    let row = row_ids[pos];
                    let key = EngramRowKey {
                        module: 0,
                        row_id: row,
                    };
                    if cache.get_into(key, dst)? {
                        hits += 1;
                    } else {
                        miss_positions.push((pos, row));
                        if let std::collections::hash_map::Entry::Vacant(e) =
                            unique_miss_idx.entry(row)
                        {
                            e.insert(unique_misses.len());
                            unique_misses.push(row);
                        }
                    }
                }
            }
        }

        if !unique_misses.is_empty() {
            let fetched = if unique_misses.len() >= MIN_PARALLEL_PREAD_MISSES {
                self.pool.read_rows_batch(
                    &unique_misses,
                    self.tensor.file_offset,
                    row_bytes,
                    self.tensor.total_rows,
                )?
            } else {
                let mut buf = vec![0u8; unique_misses.len() * row_bytes];
                for (i, &row) in unique_misses.iter().enumerate() {
                    let off = i * row_bytes;
                    self.read_single_row_raw(row, &mut buf[off..off + row_bytes])?;
                }
                buf
            };

            {
                let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
                for (i, &row) in unique_misses.iter().enumerate() {
                    let off = i * row_bytes;
                    let key = EngramRowKey {
                        module: 0,
                        row_id: row,
                    };
                    cache.insert(key, &fetched[off..off + row_bytes])?;
                }
            }

            for &(pos, row) in &miss_positions {
                let idx = unique_miss_idx[&row];
                let src = &fetched[idx * row_bytes..(idx + 1) * row_bytes];
                let dst = &mut dst_raw_bytes[pos * row_bytes..(pos + 1) * row_bytes];
                dst.copy_from_slice(src);
            }
        }

        Ok(EngramBatchStats {
            lookups: hits + miss_positions.len(),
            hits,
            misses: miss_positions.len(),
            unique_disk_reads: unique_misses.len(),
        })
    }

    fn gather_raw_rows_into(
        &self,
        ple_slot: usize,
        tokens: &[u32],
        history: &[i32],
        dst_raw_bytes: &mut [u8],
        keep_out: Option<&mut [f32]>,
    ) -> Result<EngramBatchStats, EngramStoreError> {
        let tokens_i32: Vec<i32> = tokens
            .iter()
            .map(|&tok| i32::try_from(tok).unwrap_or(ENGRAM_DEAD_TOKEN))
            .collect();
        self.gather_raw_rows_i32_into(ple_slot, &tokens_i32, history, dst_raw_bytes, keep_out)
    }
}

/// NVMe-backed `IQ4_NL` Engram lookup store with `QD = 16` per-worker `F_NOCACHE`
/// file descriptors, bounded compressed-`144 B` host Clock-LRU, and async prefetcher.
pub struct NvmeIq4NlEngramStore {
    inner: Arc<StoreInner>,
    prefetch_queue: Arc<PrefetchQueue>,
    prefetch_workers: Vec<JoinHandle<()>>,
}

impl NvmeIq4NlEngramStore {
    /// Open `per_layer_token_embd.weight` with `QD = 16` independent `F_NOCACHE`
    /// file descriptors and a bounded host-RAM Clock-LRU cache (`cache_bytes`).
    pub fn open(
        tensor: ExternalEngramTensor,
        config: DeepSeekV4EngramConfig,
        cache_bytes: usize,
        pread_threads: usize,
    ) -> Result<Self, EngramStoreError> {
        if tensor.head_dim != config.head_dim {
            return Err(EngramStoreError::InvalidParameter(format!(
                "Engram tensor head_dim ({}) != config.head_dim ({})",
                tensor.head_dim, config.head_dim
            )));
        }
        if !tensor.head_dim.is_multiple_of(IQ4_NL_BLOCK_VALUES) {
            return Err(EngramStoreError::InvalidParameter(format!(
                "IQ4_NL head_dim ({}) must be a multiple of {IQ4_NL_BLOCK_VALUES}",
                tensor.head_dim
            )));
        }
        let expected_row_bytes = (tensor.head_dim / IQ4_NL_BLOCK_VALUES) * IQ4_NL_BLOCK_BYTES;
        if tensor.row_bytes != expected_row_bytes {
            return Err(EngramStoreError::InvalidParameter(format!(
                "IQ4_NL row_bytes ({}) != expected {expected_row_bytes} for head_dim {}",
                tensor.row_bytes, tensor.head_dim
            )));
        }
        let min_rows = config.min_table_rows();
        if tensor.total_rows < min_rows {
            return Err(EngramStoreError::InvalidParameter(format!(
                "Engram table has {} rows, need at least {min_rows}",
                tensor.total_rows
            )));
        }

        let meta = std::fs::metadata(&tensor.path).map_err(|err| EngramStoreError::Io {
            path: tensor.path.clone(),
            reason: err.to_string(),
        })?;
        let payload_bytes = tensor
            .total_rows
            .checked_mul(tensor.row_bytes as u64)
            .ok_or_else(|| EngramStoreError::InvalidParameter("Engram payload overflow".into()))?;
        let expected_end = tensor
            .file_offset
            .checked_add(payload_bytes)
            .ok_or_else(|| {
                EngramStoreError::InvalidParameter("Engram end offset overflow".into())
            })?;
        if meta.len() < expected_end {
            return Err(EngramStoreError::FileTooShort {
                path: tensor.path,
                expected_end,
                file_len: meta.len(),
            });
        }

        let n_heads = config.heads_per_layer();
        let mut modules = Vec::with_capacity(config.layers.len());
        for slot in 0..config.layers.len() {
            let mult =
                &config.layer_multipliers[slot * config.ngram_size..(slot + 1) * config.ngram_size];
            let primes = config.head_vocab_sizes[slot * n_heads..(slot + 1) * n_heads].to_vec();
            let offsets = config.head_offsets[slot * n_heads..(slot + 1) * n_heads].to_vec();
            modules.push(EngramNgramModuleSpec::new(
                config.ngram_size,
                mult,
                primes,
                offsets,
            )?);
        }
        let hasher = EngramNgramHasher::new(
            config.token_map.clone(),
            config.pad_token_id as i32,
            config.ngram_size,
            config.heads_per_ngram,
            modules,
        )?
        .with_history_policy(EngramHistoryPolicy::CascadeBlocked);

        let direct_fd = crate::mmap::open_nocache_readonly(&tensor.path).map_err(|err| {
            EngramStoreError::Io {
                path: tensor.path.clone(),
                reason: err.to_string(),
            }
        })?;
        let pool = PerWorkerFdPreadPool::open(
            &tensor.path,
            if pread_threads == 0 {
                DEFAULT_ENGRAM_PREAD_THREADS
            } else {
                pread_threads
            },
        )?;
        let cache = RawEngramClockCache::with_byte_budget(cache_bytes, tensor.row_bytes)?;

        let inner = Arc::new(StoreInner {
            tensor,
            config,
            hasher,
            direct_fd,
            pool,
            cache: Mutex::new(cache),
        });

        let prefetch_queue = Arc::new(PrefetchQueue {
            state: Mutex::new(PrefetchQueueState {
                tasks: VecDeque::new(),
                closed: false,
            }),
            cv: Condvar::new(),
        });

        let mut prefetch_workers = Vec::with_capacity(DEFAULT_PREFETCH_WORKERS);
        for idx in 0..DEFAULT_PREFETCH_WORKERS {
            let inner_ref = Arc::clone(&inner);
            let queue_ref = Arc::clone(&prefetch_queue);
            let handle = std::thread::Builder::new()
                .name(format!("dsv4-engram-prefetch-{idx}"))
                .spawn(move || prefetch_worker_loop(inner_ref, queue_ref))
                .map_err(|err| EngramStoreError::Io {
                    path: inner.tensor.path.clone(),
                    reason: format!("failed to spawn Engram prefetch worker: {err}"),
                })?;
            prefetch_workers.push(handle);
        }

        Ok(Self {
            inner,
            prefetch_queue,
            prefetch_workers,
        })
    }

    /// Engram metadata configuration.
    pub fn config(&self) -> &DeepSeekV4EngramConfig {
        &self.inner.config
    }

    /// Backing external tensor metadata.
    pub fn tensor(&self) -> &ExternalEngramTensor {
        &self.inner.tensor
    }

    /// Underlying `blocks::engram::EngramNgramHasher`.
    pub fn hasher(&self) -> &EngramNgramHasher {
        &self.inner.hasher
    }

    /// Number of independent per-worker `F_NOCACHE` file descriptors in the `pread` pool.
    pub fn pread_worker_count(&self) -> usize {
        self.inner.pool.worker_count()
    }

    /// Gather compressed `IQ4_NL` rows (`[tokens.len(), heads_per_layer, row_bytes]`)
    /// for Engram module `ple_slot`, filling optional per-token `keep_out` (`1.0` text, `0.0` dead).
    pub fn gather_raw_rows_into(
        &self,
        ple_slot: usize,
        tokens: &[u32],
        history: &[i32],
        dst_raw_bytes: &mut [u8],
        keep_out: Option<&mut [f32]>,
    ) -> Result<EngramBatchStats, EngramStoreError> {
        self.inner
            .gather_raw_rows_into(ple_slot, tokens, history, dst_raw_bytes, keep_out)
    }

    /// Hash `i32` tokens (where [`ENGRAM_DEAD_TOKEN`] marks an image/embedding position)
    /// against `history` using [`EngramHistoryPolicy::CascadeBlocked`], returning
    /// `(row_ids, valid)` of length `tokens.len() * heads_per_layer`.
    pub fn hash_tokens_with_dead(
        &self,
        ple_slot: usize,
        tokens: &[i32],
        history: &[i32],
    ) -> Result<(Vec<u64>, Vec<u8>), EngramStoreError> {
        self.inner.hash_slot_i32(ple_slot, tokens, history)
    }

    /// Gather compressed `IQ4_NL` rows for `i32` tokens that may include
    /// [`ENGRAM_DEAD_TOKEN`] (`-1`) image/embedding positions.
    ///
    /// Dead positions receive `keep_out[t] = 0.0`, zeroed raw bytes, and trigger
    /// zero cache lookups or NVMe disk reads, while cascading `DEAD` into
    /// subsequent tokens' n-gram windows.
    pub fn gather_raw_rows_with_dead_into(
        &self,
        ple_slot: usize,
        tokens: &[i32],
        history: &[i32],
        dst_raw_bytes: &mut [u8],
        keep_out: Option<&mut [f32]>,
    ) -> Result<EngramBatchStats, EngramStoreError> {
        self.inner
            .gather_raw_rows_i32_into(ple_slot, tokens, history, dst_raw_bytes, keep_out)
    }

    /// Launch non-blocking token-ahead / chunk-ahead async prefetch across all Engram layers.
    pub fn prefetch_tokens(&self, tokens: &[u32], history: &[i32]) -> EngramPrefetchTicket {
        let state = Arc::new(PrefetchState {
            done: Mutex::new(false),
            cv: Condvar::new(),
            result: Mutex::new(None),
        });
        let task = PrefetchTask {
            tokens: tokens.to_vec(),
            history: history.to_vec(),
            state: Arc::clone(&state),
        };
        {
            let mut state = self
                .prefetch_queue
                .state
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            state.tasks.push_back(task);
        }
        self.prefetch_queue.cv.notify_one();
        EngramPrefetchTicket { state }
    }

    /// Non-destructively evict resident rows in Clock second-chance order to free
    /// at least `target_evict_bytes` of raw payload bytes without shrinking cache
    /// capacity, allowing the cache to refill automatically once memory pressure
    /// returns to `Normal`.
    ///
    /// Returns the raw payload bytes evicted.
    pub fn evict_cache_bytes(&self, target_evict_bytes: usize) -> usize {
        self.inner
            .cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .evict_bytes(target_evict_bytes)
    }

    /// Dynamically shrink the host Clock-LRU cache to fit within `max_bytes`
    /// (called by `engine` unified UMA pressure shedding).
    ///
    /// Returns the reduction in estimated host-RAM bytes.
    pub fn shrink_to_bytes(&self, max_bytes: usize) -> usize {
        self.inner
            .cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .shrink_to_bytes(max_bytes)
    }

    /// Snapshot current host Clock-LRU hit/miss/eviction statistics.
    pub fn cache_stats(&self) -> EngramCacheStats {
        self.inner
            .cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stats()
    }

    /// Current estimated host-RAM footprint of the Clock-LRU cache in bytes.
    pub fn cache_estimated_bytes(&self) -> usize {
        self.inner
            .cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .estimated_bytes()
    }

    /// Clear all cached rows without changing cache capacity.
    pub fn clear_cache(&self) {
        self.inner
            .cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }
}

impl Drop for NvmeIq4NlEngramStore {
    fn drop(&mut self) {
        {
            let mut state = self
                .prefetch_queue
                .state
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            state.closed = true;
        }
        self.prefetch_queue.cv.notify_all();
        for handle in self.prefetch_workers.drain(..) {
            let _ = handle.join();
        }
    }
}

impl RawEngramRowSource for NvmeIq4NlEngramStore {
    fn table_count(&self) -> usize {
        self.inner.config.layers.len()
    }

    fn table_layer(&self, table_index: usize) -> Result<usize, EngramError> {
        self.inner
            .config
            .layers
            .get(table_index)
            .copied()
            .ok_or(EngramError::IndexOutOfBounds {
                field: "table_index",
                index: table_index,
                len: self.inner.config.layers.len(),
            })
    }

    fn table_dim(&self, table_index: usize) -> Result<usize, EngramError> {
        if table_index >= self.inner.config.layers.len() {
            return Err(EngramError::IndexOutOfBounds {
                field: "table_index",
                index: table_index,
                len: self.inner.config.layers.len(),
            });
        }
        Ok(self.inner.tensor.head_dim)
    }

    fn table_rows(&self, table_index: usize) -> Result<u64, EngramError> {
        if table_index >= self.inner.config.layers.len() {
            return Err(EngramError::IndexOutOfBounds {
                field: "table_index",
                index: table_index,
                len: self.inner.config.layers.len(),
            });
        }
        Ok(self.inner.tensor.total_rows)
    }

    fn row_bytes(&self, table_index: usize) -> Result<usize, EngramError> {
        if table_index >= self.inner.config.layers.len() {
            return Err(EngramError::IndexOutOfBounds {
                field: "table_index",
                index: table_index,
                len: self.inner.config.layers.len(),
            });
        }
        Ok(self.inner.tensor.row_bytes)
    }

    fn read_row_raw(
        &self,
        table_index: usize,
        row: u64,
        dst: &mut [u8],
    ) -> Result<(), EngramError> {
        if table_index >= self.inner.config.layers.len() {
            return Err(EngramError::IndexOutOfBounds {
                field: "table_index",
                index: table_index,
                len: self.inner.config.layers.len(),
            });
        }
        self.inner
            .read_single_row_raw(row, dst)
            .map_err(|err| match err {
                EngramStoreError::RowOutOfBounds { row, total_rows } => {
                    EngramError::RowOutOfBounds {
                        table_index,
                        row,
                        num_rows: total_rows,
                    }
                }
                EngramStoreError::LengthMismatch { expected, actual } => {
                    EngramError::ShapeMismatch {
                        field: "dst",
                        expected,
                        actual,
                    }
                }
                other => EngramError::Io {
                    reason: other.to_string(),
                },
            })
    }
}

fn prefetch_worker_loop(inner: Arc<StoreInner>, queue: Arc<PrefetchQueue>) {
    loop {
        let task = {
            let mut state = queue.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(t) = state.tasks.pop_front() {
                    break t;
                }
                if state.closed {
                    return;
                }
                state = queue.cv.wait(state).unwrap_or_else(|e| e.into_inner());
            }
        };

        let outcome = (|| -> Result<EngramBatchStats, EngramStoreError> {
            let mut seen = HashMap::new();
            let mut unique = Vec::new();
            for ple_slot in 0..inner.config.layers.len() {
                let (row_ids, _valid) = inner.hash_slot(ple_slot, &task.tokens, &task.history)?;
                for row in row_ids {
                    if seen.insert(row, ()).is_none() {
                        unique.push(row);
                    }
                }
            }
            inner.warm_rows(&unique)
        })();

        {
            let mut res = task.state.result.lock().unwrap_or_else(|e| e.into_inner());
            *res = Some(outcome.map_err(|e| e.to_string()));
        }
        {
            let mut done = task.state.done.lock().unwrap_or_else(|e| e.into_inner());
            *done = true;
        }
        task.state.cv.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    struct TempEngramFixture {
        path: PathBuf,
        tensor: ExternalEngramTensor,
        config: DeepSeekV4EngramConfig,
    }

    impl TempEngramFixture {
        fn create(tag: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let id = SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "genie-dsv41-engram-{tag}-{}-{id}.bin",
                std::process::id()
            ));

            let head_dim = 256usize;
            let row_bytes = (head_dim / IQ4_NL_BLOCK_VALUES) * IQ4_NL_BLOCK_BYTES; // 144 B
            let primes: [u64; 24] = [
                17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101,
                103, 107, 109, 113,
            ];
            let mut head_offsets = Vec::with_capacity(24);
            let mut head_vocab_sizes = Vec::with_capacity(24);
            let mut total_rows = 0u64;
            for &p in &primes {
                head_offsets.push(total_rows);
                head_vocab_sizes.push(p);
                total_rows += p;
            }

            let mut payload = vec![0u8; (total_rows as usize) * row_bytes];
            for row in 0..(total_rows as usize) {
                let start = row * row_bytes;
                let tag_byte = ((row * 31 + 7) & 0xFF) as u8;
                payload[start..start + row_bytes].fill(tag_byte);
                payload[start..start + 8].copy_from_slice(&(row as u64).to_le_bytes());
            }
            let mut file = File::create(&path).expect("create temp engram backing file");
            file.write_all(&payload).expect("write temp engram rows");

            let tensor = ExternalEngramTensor {
                path: path.clone(),
                file_offset: 0,
                total_rows,
                head_dim,
                row_bytes,
            };
            let config = DeepSeekV4EngramConfig {
                layers: vec![1],
                ngram_size: 4,
                heads_per_ngram: 8,
                head_dim,
                layer_multipliers: vec![101, 211, 307, 401],
                head_offsets,
                head_vocab_sizes,
                pad_token_id: 0,
                token_map: (0..64i32).collect(),
            };
            Self {
                path,
                tensor,
                config,
            }
        }
    }

    impl Drop for TempEngramFixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
        }
    }

    #[test]
    fn shutdown_stress_50x_pread_pool_and_engram_store_no_deadlock() {
        let fixture = TempEngramFixture::create("shutdown-stress");
        let tokens: Vec<u32> = (1..=16).collect();
        let row_ids: Vec<u64> = (0..12).collect();

        for iter in 0..50usize {
            let pool = PerWorkerFdPreadPool::open(&fixture.path, 4).expect("open pread pool");
            if iter % 2 == 0 {
                let bytes = pool
                    .read_rows_batch(
                        &row_ids,
                        fixture.tensor.file_offset,
                        fixture.tensor.row_bytes,
                        fixture.tensor.total_rows,
                    )
                    .expect("pread batch");
                assert_eq!(bytes.len(), row_ids.len() * fixture.tensor.row_bytes);
            }
            drop(pool);
        }

        for iter in 0..50usize {
            let store = NvmeIq4NlEngramStore::open(
                fixture.tensor.clone(),
                fixture.config.clone(),
                64 * 1024,
                4,
            )
            .expect("open engram store");
            let ticket = store.prefetch_tokens(&tokens, &[]);
            if iter % 3 == 0 {
                let stats = ticket.wait().expect("prefetch wait");
                assert!(stats.unique_disk_reads > 0);
            }
            // Also deliberately drop store immediately while prefetch may still be queued/running!
            drop(store);
        }
    }

    #[test]
    fn non_destructive_evict_cache_bytes_and_clear_cache_preserve_capacity() {
        let fixture = TempEngramFixture::create("evict-preserve-cap");
        let store = NvmeIq4NlEngramStore::open(
            fixture.tensor.clone(),
            fixture.config.clone(),
            256 * 1024,
            4,
        )
        .expect("open engram store");

        let initial_capacity = store.cache_stats().capacity;
        assert!(initial_capacity > 256, "capacity={initial_capacity}");

        let tokens: Vec<u32> = (1..=16).collect();
        let row_bytes = fixture.tensor.row_bytes;
        let mut buf = vec![0u8; tokens.len() * fixture.config.heads_per_layer() * row_bytes];
        let mut keep = vec![0.0f32; tokens.len()];

        // Cold gather populates the Clock-LRU cache.
        let cold = store
            .gather_raw_rows_into(0, &tokens, &[], &mut buf, Some(&mut keep))
            .expect("cold gather");
        assert!(cold.unique_disk_reads > 0);
        let filled_stats = store.cache_stats();
        assert_eq!(filled_stats.capacity, initial_capacity);
        assert!(filled_stats.len > 0);

        // Warm gather hits 100% of rows in cache.
        let warm = store
            .gather_raw_rows_into(0, &tokens, &[], &mut buf, None)
            .expect("warm gather");
        assert_eq!(warm.misses, 0);
        assert_eq!(warm.hits, warm.lookups);

        // Partial non-destructive eviction frees payload bytes without shrinking capacity.
        let target_evict = 10 * row_bytes;
        let evicted_bytes = store.evict_cache_bytes(target_evict);
        assert_eq!(evicted_bytes, target_evict);
        let after_evict = store.cache_stats();
        assert_eq!(after_evict.capacity, initial_capacity);
        assert_eq!(after_evict.len, filled_stats.len - 10);

        // Subsequent gather refills the evicted rows and then hits 100% again.
        let refill = store
            .gather_raw_rows_into(0, &tokens, &[], &mut buf, None)
            .expect("refill gather");
        assert!(refill.misses > 0);
        assert_eq!(store.cache_stats().len, filled_stats.len);
        assert_eq!(store.cache_stats().capacity, initial_capacity);
        let warm_again = store
            .gather_raw_rows_into(0, &tokens, &[], &mut buf, None)
            .expect("warm again");
        assert_eq!(warm_again.misses, 0);

        // Full clear_cache empties resident entries while keeping full capacity intact.
        store.clear_cache();
        let after_clear = store.cache_stats();
        assert_eq!(after_clear.len, 0);
        assert_eq!(after_clear.capacity, initial_capacity);

        let after_clear_refill = store
            .gather_raw_rows_into(0, &tokens, &[], &mut buf, None)
            .expect("refill after clear");
        assert_eq!(after_clear_refill.hits, 0);
        assert_eq!(after_clear_refill.misses, after_clear_refill.lookups);
        assert_eq!(store.cache_stats().len, filled_stats.len);
        assert_eq!(store.cache_stats().capacity, initial_capacity);
    }

    #[test]
    fn dead_token_cascade_matches_llama_cpp_engram_hash_and_skips_io() {
        let fixture = TempEngramFixture::create("dead-cascade");
        let store = NvmeIq4NlEngramStore::open(
            fixture.tensor.clone(),
            fixture.config.clone(),
            256 * 1024,
            4,
        )
        .expect("open engram store");

        let cfg = &fixture.config;
        let n_gram = cfg.ngram_size; // 4
        let n_head = cfg.heads_per_ngram; // 8
        let n_cols = cfg.heads_per_layer(); // 24
        let pad = cfg.token_map[cfg.pad_token_id as usize] as u64;

        // Reference implementation mirroring `llama.cpp/src/models/deepseek41.cpp` `engram_hash`.
        let llama_cpp_ref = |seq: &[i32]| -> Vec<u64> {
            let cid = |t: i32| -> i64 {
                if t < 0 || (t as usize) >= cfg.token_map.len() {
                    i64::from(ENGRAM_DEAD_TOKEN)
                } else {
                    i64::from(cfg.token_map[t as usize])
                }
            };
            let mut out = vec![0u64; seq.len() * n_cols];
            for (i, &tok) in seq.iter().enumerate() {
                let mut toks = [pad; 4];
                let c0 = cid(tok);
                let mut blocked = c0 == i64::from(ENGRAM_DEAD_TOKEN);
                toks[0] = if blocked { pad } else { c0 as u64 };
                for (s, slot) in toks.iter_mut().enumerate().take(n_gram).skip(1) {
                    let c = if i < s {
                        i64::from(ENGRAM_DEAD_TOKEN)
                    } else {
                        cid(seq[i - s])
                    };
                    blocked = blocked || c == i64::from(ENGRAM_DEAD_TOKEN);
                    *slot = if blocked { pad } else { c as u64 };
                }
                let mut rolling = toks[0].wrapping_mul(cfg.layer_multipliers[0]);
                for (o, &tok_o) in toks.iter().enumerate().take(n_gram).skip(1) {
                    rolling ^= tok_o.wrapping_mul(cfg.layer_multipliers[o]);
                    for h in 0..n_head {
                        let col = (o - 1) * n_head + h;
                        out[i * n_cols + col] =
                            (rolling % cfg.head_vocab_sizes[col]) + cfg.head_offsets[col];
                    }
                }
            }
            out
        };

        // Sequence: [t0, t1, t2, DEAD, t3, t4, t5, t6] — single image token between text runs.
        // Verifies CascadeBlocked prevents t0..t2 from leaking across DEAD into t3, t4, t5.
        let full_seq: [i32; 8] = [5, 11, 17, ENGRAM_DEAD_TOKEN, 23, 29, 31, 37];
        let expected_rows = llama_cpp_ref(&full_seq);

        // 1. Whole-sequence hashing with inline DEAD matches llama.cpp bit-for-bit.
        let (got_full, valid_full) = store
            .hash_tokens_with_dead(0, &full_seq, &[])
            .expect("hash full seq");
        assert_eq!(got_full, expected_rows);
        for (pos, chunk) in valid_full.chunks_exact(n_cols).enumerate() {
            let expected_valid = u8::from(full_seq[pos] != ENGRAM_DEAD_TOKEN);
            assert!(chunk.iter().all(|&v| v == expected_valid));
        }

        // 2. Split across image boundary with rolling history `[t1, t2, DEAD]` matches
        //    both full-sequence hashing and fresh-start `[t3, t4, t5, t6]`!
        let history_after_single_dead = [11i32, 17, ENGRAM_DEAD_TOKEN];
        let post_image_text = [23i32, 29, 31, 37];
        let (got_split, valid_split) = store
            .hash_tokens_with_dead(0, &post_image_text, &history_after_single_dead)
            .expect("hash split seq");
        assert_eq!(got_split, expected_rows[4 * n_cols..]);
        assert!(valid_split.iter().all(|&v| v == 1));

        // Crucially, post_image_text hashed after `[t1, t2, DEAD]` MUST equal hashing
        // post_image_text at sequence start (no pre-image tokens leak through DEAD!).
        let (got_fresh, _) = store
            .hash_tokens_with_dead(0, &post_image_text, &[])
            .expect("hash fresh seq");
        assert_eq!(got_split, got_fresh);

        // Changing pre-image history before DEAD does NOT alter post-image hashes.
        let alt_history = [41i32, 43, ENGRAM_DEAD_TOKEN];
        let (got_alt, _) = store
            .hash_tokens_with_dead(0, &post_image_text, &alt_history)
            .expect("hash alt history");
        assert_eq!(got_alt, got_split);

        // Multi-token image block history `[-1, -1, -1]` also matches fresh start.
        let all_dead_hist = [ENGRAM_DEAD_TOKEN; 3];
        let (got_multi_dead, _) = store
            .hash_tokens_with_dead(0, &post_image_text, &all_dead_hist)
            .expect("hash multi dead");
        assert_eq!(got_multi_dead, got_fresh);

        // 3. Gather with pure DEAD tokens triggers zero lookups/disk reads and zeroes output.
        store.clear_cache();
        let row_bytes = fixture.tensor.row_bytes;
        let dead_only = [ENGRAM_DEAD_TOKEN; 4];
        let mut raw_dead = vec![0xAAu8; dead_only.len() * n_cols * row_bytes];
        let mut keep_dead = vec![1.0f32; dead_only.len()];
        let dead_stats = store
            .gather_raw_rows_with_dead_into(0, &dead_only, &[], &mut raw_dead, Some(&mut keep_dead))
            .expect("gather dead only");
        assert_eq!(dead_stats.lookups, 0);
        assert_eq!(dead_stats.hits, 0);
        assert_eq!(dead_stats.misses, 0);
        assert_eq!(dead_stats.unique_disk_reads, 0);
        assert!(keep_dead.iter().all(|&k| k == 0.0));
        assert!(raw_dead.iter().all(|&b| b == 0));

        // 4. Gather with mixed `[DEAD, t3, DEAD, t4]` reads ONLY text positions.
        store.clear_cache();
        let mixed = [ENGRAM_DEAD_TOKEN, 23, ENGRAM_DEAD_TOKEN, 29];
        let mut raw_mixed = vec![0xFFu8; mixed.len() * n_cols * row_bytes];
        let mut keep_mixed = vec![-1.0f32; mixed.len()];
        let mixed_stats = store
            .gather_raw_rows_with_dead_into(0, &mixed, &[], &mut raw_mixed, Some(&mut keep_mixed))
            .expect("gather mixed");
        assert_eq!(mixed_stats.lookups, 2 * n_cols);
        assert_eq!(keep_mixed, vec![0.0, 1.0, 0.0, 1.0]);
        let tok_stride = n_cols * row_bytes;
        assert!(raw_mixed[..tok_stride].iter().all(|&b| b == 0));
        assert!(raw_mixed[2 * tok_stride..3 * tok_stride]
            .iter()
            .all(|&b| b == 0));
    }
}
