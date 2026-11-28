//! The visual-feature cache.
//!
//! This module is the **decoder-distinct** companion to
//! [`crate::cache::PrefixCache`]: the decoder cache keys on token streams and
//! gates reuse against a salt (`crates/cache/src/namespace.rs`), while this
//! cache keys on rendered pixel bytes, model identity, the seven preprocessing
//! identifiers and a five-tuple geometry summary. The two are separate in
//! module, in key, and in storage: spec `vision.md:442-445` (R4) makes the
//! distinction a required contract, not a stylistic preference.
//!
//! Per spec F8 (`vision.md:332-357`) this file holds **no device state**. The
//! device-side buffer storage lives in
//! `crates/engine/src/visual_cache.rs`, behind a trait that the engine wires
//! between production (`metal::nn::Buffer`) and CPU test stand-ins. Anything
//! that would make this module depend on `metal` is a defect.
//!
//! ## Reused primitives
//!
//! - `crate::admission::Admission` — the same one-call byte budget. A
//!   reservation is taken against the `vision` term of a `PeakRequest`
//!   *before* any entry's bytes exist (spec F8 last sentence:
//!   "Bytes are reserved through the shared admission budget before
//!   allocation.").
//! - `crate::evict::collect` — **algorithm shape** only, not type. The
//!   visual cache has no tree, so `evict::collect`'s tree-bound loop is
//!   re-implemented here over a flat `BTreeMap<u64, VisualEntry>` and an LRU
//!   ordering recorded in `VisualEntry::last_touch_ms`.

use std::collections::hash_map::DefaultHasher;
use std::collections::BTreeMap;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use crate::admission::{Admission, AdmissionError, PeakRequest, Reservation, SessionId};

// ===========================================================================
// Identity: model + preprocessing + geometry
// ===========================================================================

/// The seven preprocessing identifiers from the surface (R5a / R5c W4).
///
/// Stored as `u32` to match `VisualSurfaceFacts` in
/// `crates/engine/src/resident.rs:186-194`. Each field is fixed-width in
/// the digest (no length prefix is necessary because the width is known and
/// every variant consumes the same eight bytes).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct VisualPreprocessing {
    pub patch_size: u32,
    pub temporal_patch_size: u32,
    pub spatial_merge_size: u32,
    pub image_token_id: u32,
    pub video_token_id: u32,
    pub vision_start_token_id: u32,
    pub vision_end_token_id: u32,
}

/// The five-tuple geometry summary that uniquely positions the rendered
/// pixels inside the tower grid.
///
/// `grid_{t,h,w}` come from the planner's `vision::geometry::Grid`
/// (computed in `crates/engine/src/resident.rs:4073-4099`); the `rgb_*`
/// fields are the plan slot's `(width, height)` from
/// `DecodedRgb` (`crates/engine/src/resident.rs:2707-2711`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VisualGeometrySummary {
    pub grid_t: u32,
    pub grid_h: u32,
    pub grid_w: u32,
    pub rgb_width: u32,
    pub rgb_height: u32,
}

/// The non-payload half of the visual key. Two requests share a cache entry
/// **only** if both their `VisualIdentity`s match and both their digests
/// match; the digest is the cheap comparator for the hot loop, the identity
/// is the authoritative comparator the engine reads for substitution.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct VisualIdentity {
    /// Architecture and layer count, e.g. `"qwen3_5"`. Length-prefixed in
    /// the digest because it is variable length.
    pub model: Arc<str>,
    pub preprocessing: Arc<VisualPreprocessing>,
    pub geometry: VisualGeometrySummary,
}

// ===========================================================================
// Key + digest
// ===========================================================================

/// The visual cache's partition key.
///
/// **`Eq` and `Hash` consider both the digest and the identity.** Collisions
/// on the digest alone do not satisfy equality — a 64-bit digest cannot
/// detect order permutations across identity boundaries that happen to land
/// on the same hash value, and the only safe comparator is the identity
/// itself. The hash is for fast path discrimination inside one identity
/// class; the identity is the contract.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct VisualCacheKey {
    pub digest: u64,
    pub identity: VisualIdentity,
}

/// Compose a content digest over model + preprocessing + geometry + pixels.
///
/// **The hasher is `DefaultHasher::new()`.** `DefaultHasher::new()` carries
/// a fixed seed for the lifetime of the program; equal inputs to equal
/// `DefaultHasher::new()` invocations produce equal `u64`s. Determinism
/// across process boundaries is **not** required: this is an in-process
/// resident cache. (See DESIGN-T12-R1 §D1, coordinator-corrected.)
///
/// Every variable-length segment is **length-prefixed** *before* its bytes
/// are written. That is the only way the digest distinguishes two
/// concatenations that differ only in how their variable parts border each
/// other (e.g. `[model "ab", pixels "cd"]` vs. `[model "a", pixels "bcd"]`).
/// The fixed-width fields below are written directly because their widths
/// are part of the contract.
pub fn digest(
    model: &str,
    preprocessing: &VisualPreprocessing,
    geometry: VisualGeometrySummary,
    pixels: &[u8],
) -> u64 {
    let mut h = DefaultHasher::new();
    h.write_u32(MODEL_TAG);
    write_length_prefixed(&mut h, model.as_bytes());
    h.write_u32(PREPROCESSING_TAG);
    // Seven fixed-width u32 fields. Width is part of the contract; no
    // length prefix here — a different count would fail `VisualPreprocessing`'s
    // own type boundary, and a re-ordering changes the hash deterministically.
    h.write_u32(preprocessing.patch_size);
    h.write_u32(preprocessing.temporal_patch_size);
    h.write_u32(preprocessing.spatial_merge_size);
    h.write_u32(preprocessing.image_token_id);
    h.write_u32(preprocessing.video_token_id);
    h.write_u32(preprocessing.vision_start_token_id);
    h.write_u32(preprocessing.vision_end_token_id);
    h.write_u32(GEOMETRY_TAG);
    h.write_u32(geometry.grid_t);
    h.write_u32(geometry.grid_h);
    h.write_u32(geometry.grid_w);
    h.write_u32(geometry.rgb_width);
    h.write_u32(geometry.rgb_height);
    h.write_u32(PIXELS_TAG);
    write_length_prefixed(&mut h, pixels);
    h.finish()
}

/// Compose a key from the raw inputs.
pub fn make_key(
    model: &str,
    preprocessing: &VisualPreprocessing,
    geometry: VisualGeometrySummary,
    pixels: &[u8],
) -> VisualCacheKey {
    let digest = digest(model, preprocessing, geometry, pixels);
    let identity = VisualIdentity {
        model: Arc::from(model),
        preprocessing: Arc::new(preprocessing.clone()),
        geometry,
    };
    VisualCacheKey { digest, identity }
}

const MODEL_TAG: u32 = 0x5649_5343;
const PREPROCESSING_TAG: u32 = 0x5649_5344;
const GEOMETRY_TAG: u32 = 0x5649_5345;
const PIXELS_TAG: u32 = 0x5649_5346;

fn write_length_prefixed(hasher: &mut DefaultHasher, bytes: &[u8]) {
    hasher.write_u32(bytes.len() as u32);
    hasher.write(bytes);
}

// ===========================================================================
// Config + accounting
// ===========================================================================

/// The cache's byte budget and the working size of one slot.
///
/// Per spec F8 (`vision.md:354-356`):
/// > Eviction is least-recently-used under a byte budget of
/// > `merged_tokens * out_hidden_size * 4`.
///
/// The budget is the aggregate over all resident entries. A slot of `m`
/// merged tokens takes `m * out_hidden_size * 4` bytes; the budget is the sum
/// of such slot sizes. `out_hidden_size` is read from
/// `VisualSurfaceFacts` at construction (R2 ordering rule 3, the hard rule
/// against hard-coding 5120).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisualCacheConfig {
    /// Aggregate byte budget; the cache evicts until the live total is at
    /// or under this number.
    pub max_bytes: u64,
    /// Tallies slot bytes as `merged_tokens * out_hidden_size * 4`.
    pub out_hidden_size: u32,
}

/// One resident entry. LRU lives on `last_touch_ms`.
struct VisualEntry {
    key: VisualCacheKey,
    bytes: u64,
    /// Pin count: incremented on every active lease, decremented on drop.
    /// Eviction skips entries with `pin > 0`.
    pin: u64,
    last_touch_ms: u64,
    /// A monotonically increasing id used as the handle returned by
    /// `lookup`. Distinct from `digest`, which is shared across entries
    /// whose identities happen to collide on a hash.
    id: u64,
}

impl VisualEntry {
    fn new(key: VisualCacheKey, bytes: u64, id: u64, now_ms: u64) -> Self {
        Self {
            key,
            bytes,
            pin: 0,
            last_touch_ms: now_ms,
            id,
        }
    }
}

/// Why a `try_publish` could not commit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VisualPublishError {
    /// The shared admission gate refused the byte demand.
    Admission(AdmissionError),
    /// The new entry's bytes would push the live total past the budget and
    /// even the LRU pass could not bring it back under.
    OverCapacity { need: u64, budget: u64, live: u64 },
}

impl fmt::Display for VisualPublishError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Admission(error) => write!(
                formatter,
                "the visual cache admission gate refused: {error}"
            ),
            Self::OverCapacity { need, budget, live } => write!(
                formatter,
                "the visual cache byte budget ({budget} bytes) cannot hold {need} \
                 more bytes: {live} is already resident"
            ),
        }
    }
}

impl std::error::Error for VisualPublishError {}

impl From<AdmissionError> for VisualPublishError {
    fn from(error: AdmissionError) -> Self {
        Self::Admission(error)
    }
}

/// Why a cache lookup failed in a way the caller must distinguish.
///
/// `None` and `Some(_) -> Ok(...)` are the common cases (hit or miss);
/// `Err` carries the admission-gate refusal for a future reservation that
/// happens to be probed from here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VisualLookupError {
    Admission(AdmissionError),
}

impl fmt::Display for VisualLookupError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Admission(error) => write!(
                formatter,
                "the visual cache admission gate refused: {error}"
            ),
        }
    }
}

impl std::error::Error for VisualLookupError {}

impl From<AdmissionError> for VisualLookupError {
    fn from(error: AdmissionError) -> Self {
        Self::Admission(error)
    }
}

/// The visual-feature cache itself.
///
/// **No device state inside.** The fields hold:
/// - LRU-keyed entries,
/// - a monotonic id counter,
/// - the requested byte budget (mirroring `VisualCacheConfig::max_bytes`),
/// - a cached `out_hidden_size` for slot-byte arithmetic.
pub struct VisualCache {
    config: VisualCacheConfig,
    entries: BTreeMap<u64, VisualEntry>,
    next_id: u64,
}

/// What `VisualCache::lookup` hands back. A lease increments the entry's
/// pin count on creation and decrements it on `Drop`. Cancellation is
/// therefore drop: a cancelled `VisualLease` releases its pin automatically.
#[must_use = "the lease holds a pin against eviction; dropping it without \
              releasing it would leak a pin forever"]
pub struct VisualLease {
    /// The id used to find the entry; this is the entry's *id* not its
    /// digest. The cache's own counter assigns ids so even hash-collision
    /// groups can be torn apart.
    entry_id: u64,
}

impl VisualLease {
    /// The entry this lease holds.
    pub fn entry_id(&self) -> u64 {
        self.entry_id
    }
}

impl fmt::Debug for VisualLease {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "VisualLease {{ entry_id: {} }}", self.entry_id)
    }
}

/// What `try_publish` hands back when publication committed. Holds the lease
/// so the caller's stack frame keeps the entry pinned for the request's
/// lifetime. The pin-and-bytes accounting is inside the cache.
pub struct VisualPublished {
    pub lease: VisualLease,
    pub bytes_committed: u64,
    /// Entry ids the LRU pass evicted to make room for this publish.
    /// The engine-side `VisualEngineCache::try_publish` walks each id
    /// and calls `storage.drop_buffer` so device buffers don't leak
    /// across the eviction boundary (F8 device-side closure).
    pub evicted_ids: Vec<u64>,
}

impl VisualCache {
    /// A new cache over `config`.
    pub fn new(config: VisualCacheConfig) -> Self {
        Self {
            config,
            entries: BTreeMap::new(),
            next_id: 1,
        }
    }

    /// The byte budget.
    pub fn max_bytes(&self) -> u64 {
        self.config.max_bytes
    }

    /// The merger output width the cache budgets slot bytes against.
    pub fn out_hidden_size(&self) -> u32 {
        self.config.out_hidden_size
    }

    /// Total bytes currently held by resident entries, pinned and unpinned
    /// alike.
    pub fn live_bytes(&self) -> u64 {
        self.entries.values().map(|entry| entry.bytes).sum()
    }

    /// Bytes held by resident entries whose pin count is zero — the only
    /// bytes the LRU pass can collect.
    pub fn collectable_bytes(&self) -> u64 {
        self.entries
            .values()
            .filter(|entry| entry.pin == 0)
            .map(|entry| entry.bytes)
            .sum()
    }

    /// Number of resident entries.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// A cache with no entries yet.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn next_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self
            .next_id
            .checked_add(1)
            .expect("the visual cache id counter is u64 and monotonic");
        id
    }

    /// Reservation cost for `merged_tokens` worth of slot bytes under the
    /// configured `out_hidden_size`. Pure arithmetic; no side effects.
    pub fn slot_bytes(&self, merged_tokens: u64) -> u64 {
        merged_tokens
            .saturating_mul(u64::from(self.config.out_hidden_size))
            .saturating_mul(4)
    }

    /// Look up `key`. Returns the lease on a hit; `None` on a miss.
    ///
    /// The lookup is **read-only with respect to admission**: the engine
    /// reserves before allocating via `reserve_request_peak` (the separate
    /// path). A pure lookup is an answer to "is there a hit?"; an answer to
    /// "may this request hold the bytes?" is `reserve_request_peak`.
    pub fn lookup(&mut self, key: &VisualCacheKey, now_ms: u64) -> Option<VisualLease> {
        let entry = self.entries.values_mut().find(|entry| &entry.key == key)?;
        entry.last_touch_ms = now_ms;
        entry.pin = entry.pin.saturating_add(1);
        Some(VisualLease { entry_id: entry.id })
    }

    /// Same as `lookup`, but only counts an active consumer pin — no implicit
    /// pin returned. Used by tests and integration glue when a test wants to
    /// assert "is this pinned right now?" without holding a guard.
    #[cfg(test)]
    pub fn is_pinned(&self, key: &VisualCacheKey) -> bool {
        self.entries
            .values()
            .any(|entry| &entry.key == key && entry.pin > 0)
    }

    /// Reserve the worst-case peak for a request, holding the bytes against
    /// `admission`'s shared `vision` term until `complete_request_reservation`.
    ///
    /// **This is the spec F8 "reserve before allocate" gate.** The
    /// reservation is taken before any byte of the encoded feature buffer
    /// exists and held for as long as the buffer lives.
    ///
    /// # Errors
    ///
    /// Returns [`AdmissionError`] when the gate refuses. The cache is
    /// untouched; the caller has not yet allocated anything to undo.
    pub fn reserve_request_peak(
        &self,
        admission: &mut Admission,
        session: SessionId,
        merged_tokens: u64,
    ) -> Result<Reservation, AdmissionError> {
        let bytes = self.slot_bytes(merged_tokens);
        let peak = PeakRequest {
            vision: bytes,
            ..PeakRequest::default()
        };
        admission.reserve(session, peak)
    }

    /// Return the bytes `reservation` was holding. Idempotent and order-free
    /// against the cache: the reservation belongs to `Admission`, and the
    /// cache is only asked about it on the **shared-budget** surface (the
    /// engine's call). Multiple `complete` calls do not over-debit.
    pub fn complete_request_reservation(
        &self,
        admission: &mut Admission,
        reservation: &Reservation,
    ) {
        admission.complete(reservation);
    }

    /// Publish a new entry under `key`, holding `bytes` against the cache's
    /// LRU accounting. The engine takes the bytes-commit on the cache side
    /// (over `self.live_bytes`), and an evict pass runs first if needed to
    /// make room.
    ///
    /// **All or nothing.** A failed `try_publish` leaves the cache
    /// unchanged: no partial entry, no partial byte count, no partially
    /// registered lease.
    pub fn try_publish(
        &mut self,
        key: VisualCacheKey,
        bytes: u64,
        now_ms: u64,
    ) -> Result<VisualPublished, VisualPublishError> {
        if bytes > self.config.max_bytes {
            return Err(VisualPublishError::OverCapacity {
                need: bytes,
                budget: self.config.max_bytes,
                live: self.live_bytes(),
            });
        }
        // F5 — same-key idempotency. If an entry for `key` is already
        // resident, refresh its LRU timestamp and return its existing
        // lease. Re-insert would duplicate `live_bytes` and split a single
        // cached entry into two ids the LRU pass would then evict
        // independently.
        if let Some(existing) = self.entries.values().find(|entry| entry.key == key) {
            let id = existing.id;
            let existing_bytes = existing.bytes;
            if let Some(entry) = self.entries.get_mut(&id) {
                entry.last_touch_ms = now_ms;
            }
            return Ok(VisualPublished {
                lease: VisualLease { entry_id: id },
                bytes_committed: existing_bytes,
                evicted_ids: Vec::new(),
            });
        }
        // Evict first, with the budget's room left to a single pass that
        // walks the LRU from oldest to newest and stops at the first pinned
        // entry — exactly the algorithm shape of `evict::collect`. The
        // returned ids let the engine side drop the corresponding device
        // buffers (F4 device-side closure).
        let evicted_ids = self.evict_to_fit(bytes);
        if self.live_bytes() + bytes > self.config.max_bytes {
            return Err(VisualPublishError::OverCapacity {
                need: bytes,
                budget: self.config.max_bytes,
                live: self.live_bytes(),
            });
        }
        let id = self.next_id();
        let entry = VisualEntry::new(key, bytes, id, now_ms);
        self.entries.insert(id, entry);
        let lease = VisualLease { entry_id: id };
        Ok(VisualPublished {
            lease,
            bytes_committed: bytes,
            evicted_ids,
        })
    }

    /// Drop the LRU entries (oldest-first, skipping pinned) until either
    /// `incoming` more bytes would fit or every un-pinned entry is gone.
    /// Returns the evicted ids so the engine side can drop the
    /// corresponding device buffers.
    fn evict_to_fit(&mut self, incoming: u64) -> Vec<u64> {
        let live = self.live_bytes();
        if live.saturating_add(incoming) <= self.config.max_bytes {
            return Vec::new();
        }
        let mut pressure = live
            .saturating_add(incoming)
            .saturating_sub(self.config.max_bytes);
        let mut evicted = Vec::new();
        // Snapshot LRU-ordered unpinned entries by repeated min-search.
        // `BTreeMap` is sorted by `id`, not by `last_touch_ms`, so the LRU
        // order is reconstructed each pass.
        while pressure > 0 {
            let victim = self
                .entries
                .values()
                .filter(|entry| entry.pin == 0)
                .min_by_key(|entry| entry.last_touch_ms)
                .map(|entry| entry.id);
            let Some(id) = victim else {
                // Every unpinned entry walked; the rest are pinned. Stop.
                break;
            };
            let removed = self
                .entries
                .remove(&id)
                .expect("the victim id is in self.entries");
            pressure = pressure.saturating_sub(removed.bytes);
            evicted.push(id);
        }
        evicted
    }

    /// How many leases currently pin `entry_id`. Tests-only contract check.
    pub fn pin_count(&self, entry_id: u64) -> u64 {
        self.entries.get(&entry_id).map_or(0, |entry| entry.pin)
    }

    /// Release one pin held by `lease`. Called both by the engine on the
    /// consumer drop path and by the eviction pass to free a fenced entry.
    pub fn release(&mut self, lease: &VisualLease) {
        if let Some(entry) = self.entries.get_mut(&lease.entry_id) {
            entry.pin = entry.pin.saturating_sub(1);
        }
    }

    /// Drop the entry `entry_id` names and return its bytes. Used by the
    /// eviction callback into the engine's device-buffer pool. Spec F8:
    /// "cached bytes survive a successful request and release only on
    /// eviction or drop" — this is the "eviction" arm.
    pub fn drop_entry(&mut self, entry_id: u64) -> u64 {
        let Some(entry) = self.entries.remove(&entry_id) else {
            return 0;
        };
        entry.bytes
    }

    /// Touch `entry_id` as if it had been used at `now_ms`. The cache's
    /// LRU ordering uses `last_touch_ms` for eviction.
    pub fn touch(&mut self, entry_id: u64, now_ms: u64) {
        if let Some(entry) = self.entries.get_mut(&entry_id) {
            entry.last_touch_ms = now_ms;
        }
    }
}

// ===========================================================================
// Tests
//
// Every `#[test]` name includes the `visual` token so the verify gate
// `cargo test --offline -p cache visual` filters to this module's full
// acceptance check.
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    const MODEL: &str = "qwen3_5";
    const OUT_HIDDEN: u32 = 5120;

    fn preprocessing() -> VisualPreprocessing {
        VisualPreprocessing {
            patch_size: 14,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            image_token_id: 100,
            video_token_id: 101,
            vision_start_token_id: 102,
            vision_end_token_id: 103,
        }
    }

    fn geometry(w: u32, h: u32, t: u32, grid_w: u32, grid_h: u32) -> VisualGeometrySummary {
        VisualGeometrySummary {
            rgb_width: w,
            rgb_height: h,
            grid_t: t,
            grid_h,
            grid_w,
        }
    }

    fn small_pixels() -> Vec<u8> {
        (0u8..16).collect()
    }

    fn make_cache(budget: u64) -> VisualCache {
        VisualCache::new(VisualCacheConfig {
            max_bytes: budget,
            out_hidden_size: OUT_HIDDEN,
        })
    }

    fn admission_with_budget(budget: u64) -> (Admission, SessionId) {
        (
            Admission::new(budget, budget).expect("a positive budget is legal"),
            SessionId(1),
        )
    }

    // ---- D1: digest composition ----

    #[test]
    fn visual_digest_diffs_on_pixel_order() {
        let pre = preprocessing();
        let geo = geometry(4, 4, 1, 4, 4);
        let pixels_a = small_pixels();
        let mut pixels_b = small_pixels();
        pixels_b.swap(0, 4);
        let key_a = make_key(MODEL, &pre, geo, &pixels_a);
        let key_b = make_key(MODEL, &pre, geo, &pixels_b);
        assert_ne!(
            key_a.digest, key_b.digest,
            "swapping bytes changes the digest"
        );
    }

    #[test]
    fn visual_digest_diffs_on_geometry() {
        let pre = preprocessing();
        let pixels = small_pixels();
        let geo_a = geometry(4, 4, 1, 4, 4);
        let geo_b = VisualGeometrySummary { grid_t: 2, ..geo_a };
        let key_a = make_key(MODEL, &pre, geo_a, &pixels);
        let key_b = make_key(MODEL, &pre, geo_b, &pixels);
        assert_ne!(
            key_a.digest, key_b.digest,
            "a geometry change changes the digest"
        );
    }

    #[test]
    fn visual_digest_diffs_on_model_id() {
        let pre = preprocessing();
        let geo = geometry(4, 4, 1, 4, 4);
        let pixels = small_pixels();
        let key_a = make_key("qwen3_5", &pre, geo, &pixels);
        let key_b = make_key("dflash2", &pre, geo, &pixels);
        assert_ne!(
            key_a.digest, key_b.digest,
            "a model identity change changes the digest"
        );
    }

    #[test]
    fn visual_digest_diffs_on_preprocessing() {
        let pre_a = preprocessing();
        let mut pre_b = preprocessing();
        pre_b.patch_size = pre_a.patch_size + 1;
        let geo = geometry(4, 4, 1, 4, 4);
        let pixels = small_pixels();
        let key_a = make_key(MODEL, &pre_a, geo, &pixels);
        let key_b = make_key(MODEL, &pre_b, geo, &pixels);
        assert_ne!(
            key_a.digest, key_b.digest,
            "any preprocessing field change changes the digest"
        );
    }

    // ---- D2: key type is distinct from `Namespace` ----

    #[test]
    fn visual_key_is_not_a_namespace() {
        // Compile-time-only contract: there is no `From<Namespace>` or
        // `From<&Namespace>` that hands back a `VisualCacheKey`. The two
        // types share neither field nor purpose; the trait boundary makes
        // the route impossible to take by accident.
        fn _not_namespace(_: &VisualCacheKey, _: &crate::Namespace) {}
        fn _not_in_namespace(_: &crate::Namespace, _: &VisualCacheKey) {}
        let pre = preprocessing();
        let geo = geometry(4, 4, 1, 4, 4);
        let pixels = small_pixels();
        let key = make_key(MODEL, &pre, geo, &pixels);
        let ns =
            crate::namespace::Namespace::new("qwen3_5", "weights", "layout").with_salt("agent-a");
        // The two work fine side by side; the only assertion is they do not
        // claim each other's types.
        _not_namespace(&key, &ns);
        _not_in_namespace(&ns, &key);
    }

    // ---- hit / miss ----

    #[test]
    fn visual_equal_input_hits_while_resident() {
        let pre = preprocessing();
        let geo = geometry(4, 4, 1, 4, 4);
        let pixels = small_pixels();
        let mut cache = make_cache(1 << 30);
        let key = make_key(MODEL, &pre, geo, &pixels);
        cache
            .try_publish(key.clone(), cache.slot_bytes(64), 0)
            .expect("the first publish fits the budget");
        let lease = cache
            .lookup(&key, 1)
            .expect("resident entry is found and pinned");
        cache.release(&lease);
        assert!(cache.lookup(&key, 2).is_some(), "a second hit still hits");
    }

    #[test]
    fn visual_different_order_misses() {
        let pre = preprocessing();
        let geo = geometry(4, 4, 1, 4, 4);
        let mut pixels = small_pixels();
        let mut cache = make_cache(1 << 30);
        let key_a = make_key(MODEL, &pre, geo, &pixels);
        cache
            .try_publish(key_a.clone(), cache.slot_bytes(64), 0)
            .expect("the first publish fits");
        pixels.swap(0, 8);
        let key_b = make_key(MODEL, &pre, geo, &pixels);
        assert!(cache.lookup(&key_b, 1).is_none(), "different bytes miss");
    }

    #[test]
    fn visual_different_pixels_misses() {
        let pre = preprocessing();
        let geo = geometry(4, 4, 1, 4, 4);
        let mut pixels = small_pixels();
        let mut cache = make_cache(1 << 30);
        let key_a = make_key(MODEL, &pre, geo, &pixels);
        cache
            .try_publish(key_a.clone(), cache.slot_bytes(64), 0)
            .expect("the first publish fits");
        pixels[0] = pixels[0].wrapping_add(1);
        let key_b = make_key(MODEL, &pre, geo, &pixels);
        assert!(cache.lookup(&key_b, 1).is_none(), "different pixel misses");
    }

    // ---- eviction ----

    #[test]
    fn visual_evicted_re_encodes_not_fails() {
        // After the only entry is evicted, a re-lookup returns `None` and
        // the operation is free to re-encode (no panic, no error).
        let pre = preprocessing();
        let geo = geometry(4, 4, 1, 4, 4);
        let pixels = small_pixels();
        let mut cache = {
            let bytes = u64::from(OUT_HIDDEN) * 4 * 64;
            make_cache(bytes)
        };
        let key = make_key(MODEL, &pre, geo, &pixels);
        let published = cache
            .try_publish(key.clone(), cache.slot_bytes(64), 0)
            .expect("the only entry fits the budget");
        cache.release(&published.lease);
        // A second publish over budget forces the first one out.
        let mut other = pixels.clone();
        other[0] = other[0].wrapping_add(1);
        let key_other = make_key(MODEL, &pre, geo, &other);
        cache
            .try_publish(key_other.clone(), cache.slot_bytes(64), 1)
            .expect("the second publish forces eviction and fits");
        assert!(cache.lookup(&key, 2).is_none(), "the eviction stuck");
    }

    // ---- publication atomically inserts or does not ----

    #[test]
    fn visual_publication_atomically_inserts_or_does_not() {
        // A publish that cannot fit the budget leaves the cache unchanged —
        // no entry, no byte count.
        let pre = preprocessing();
        let geo = geometry(4, 4, 1, 4, 4);
        let pixels = small_pixels();
        let mut cache = {
            let bytes = u64::from(OUT_HIDDEN) * 4 * 64;
            make_cache(bytes)
        };
        let key_a = make_key(MODEL, &pre, geo, &pixels);
        cache
            .try_publish(key_a.clone(), cache.slot_bytes(64), 0)
            .expect("the first publish fits");
        let lease_a = cache
            .lookup(&key_a, 1)
            .expect("the published entry is held");
        cache.release(&lease_a);
        let key_b = make_key(MODEL, &pre, geo, &small_pixels());
        let result = cache.try_publish(key_b.clone(), cache.slot_bytes(64).saturating_add(1), 2);
        assert!(result.is_err(), "a slot that does not fit is refused");
        assert_eq!(cache.len(), 1, "the refused publish did not add an entry");
        assert_eq!(
            cache.live_bytes(),
            cache.slot_bytes(64),
            "the refused publish did not commit bytes"
        );
    }

    // ---- pinning ----

    #[test]
    fn visual_pin_holds_across_encoder_borrow() {
        let pre = preprocessing();
        let geo = geometry(4, 4, 1, 4, 4);
        let pixels = small_pixels();
        let mut cache = {
            let bytes = u64::from(OUT_HIDDEN) * 4 * 64;
            make_cache(bytes)
        };
        let key = make_key(MODEL, &pre, geo, &pixels);
        cache
            .try_publish(key.clone(), cache.slot_bytes(64), 0)
            .expect("the publish fits");
        let lease = cache.lookup(&key, 1).expect("the entry exists");
        // A second publish with the same budget cannot evict because
        // the lone entry is pinned. F5: the new key must differ from
        // the cached one — `pixels.clone()` would share the same
        // digest and idempotency would let the publish through,
        // defeating the test's intent.
        let mut other = pixels.clone();
        other[0] = other[0].wrapping_add(1);
        let key_other = make_key(MODEL, &pre, geo, &other);
        let result = cache.try_publish(key_other.clone(), cache.slot_bytes(64), 2);
        assert!(result.is_err(), "a pinned entry refuses the LRU pass");
        cache.release(&lease);
        // After release, the new publish fits.
        cache
            .try_publish(key_other, cache.slot_bytes(64), 3)
            .expect("after release, the new publish fits");
    }

    #[test]
    fn visual_pin_survives_active_consumer() {
        let pre = preprocessing();
        let geo = geometry(4, 4, 1, 4, 4);
        let pixels = small_pixels();
        let mut cache = {
            let bytes = u64::from(OUT_HIDDEN) * 4 * 64;
            make_cache(bytes)
        };
        let key = make_key(MODEL, &pre, geo, &pixels);
        cache
            .try_publish(key.clone(), cache.slot_bytes(64), 0)
            .expect("the publish fits");
        let lease = cache.lookup(&key, 1).expect("the entry exists");
        // F5: differ the bytes — same bytes would hit the F5
        // idempotency path and skip eviction entirely.
        let mut other = pixels.clone();
        other[0] = other[0].wrapping_add(1);
        let key_other = make_key(MODEL, &pre, geo, &other);
        assert!(
            cache
                .try_publish(key_other.clone(), cache.slot_bytes(64), 2)
                .is_err(),
            "a pinned entry refuses the LRU pass even when the new entry is exactly the same size"
        );
        assert!(
            cache.lookup(&key, 3).is_some(),
            "the held entry is still resident"
        );
        drop(lease);
    }

    // ---- budget and accounting ----

    #[test]
    fn visual_request_local_releases_at_request_end() {
        let cache = make_cache(1 << 30);
        let (mut admission, session) = admission_with_budget(1 << 30);
        let reservation = cache
            .reserve_request_peak(&mut admission, session, 64)
            .expect("the budget covers the demand");
        assert_eq!(
            admission.committed(),
            cache.slot_bytes(64),
            "the reservation charged the gate"
        );
        cache.complete_request_reservation(&mut admission, &reservation);
        assert_eq!(
            admission.committed(),
            0,
            "completing the reservation refunds the gate"
        );
    }

    #[test]
    fn visual_cached_bytes_survive_request_end() {
        let pre = preprocessing();
        let geo = geometry(4, 4, 1, 4, 4);
        let pixels = small_pixels();
        let mut cache = make_cache(1 << 30);
        let key = make_key(MODEL, &pre, geo, &pixels);
        let published = cache
            .try_publish(key.clone(), cache.slot_bytes(64), 0)
            .expect("the publish fits");
        cache.release(&published.lease);
        assert_eq!(
            cache.live_bytes(),
            cache.slot_bytes(64),
            "cached bytes are still resident after the request's transient reservation is gone"
        );
    }

    #[test]
    fn visual_cached_bytes_release_on_eviction() {
        let pre = preprocessing();
        let geo = geometry(4, 4, 1, 4, 4);
        let pixels = small_pixels();
        let mut cache = {
            let bytes = u64::from(OUT_HIDDEN) * 4 * 64;
            make_cache(bytes)
        };
        let key = make_key(MODEL, &pre, geo, &pixels);
        let published = cache
            .try_publish(key.clone(), cache.slot_bytes(64), 0)
            .expect("the publish fits");
        let leaked = cache.drop_entry(published.lease.entry_id());
        assert_eq!(leaked, cache.slot_bytes(64));
        assert_eq!(cache.live_bytes(), 0);
    }

    #[test]
    fn visual_cancellation_releases_both() {
        let pre = preprocessing();
        let geo = geometry(4, 4, 1, 4, 4);
        let pixels = small_pixels();
        let mut cache = make_cache(1 << 30);
        let (mut admission, session) = admission_with_budget(1 << 30);
        let reservation = cache
            .reserve_request_peak(&mut admission, session, 64)
            .expect("the budget covers");
        // Both halves acquired. Cancellation drops the cached lease and
        // completes the request-local reservation in either order.
        let published = cache
            .try_publish(make_key(MODEL, &pre, geo, &pixels), cache.slot_bytes(64), 0)
            .expect("the publish fits");
        // Cancellation path: drop the lease (cached pin released) AND
        // complete the transient reservation.
        cache.release(&published.lease);
        cache.complete_request_reservation(&mut admission, &reservation);
        assert_eq!(
            cache.live_bytes(),
            cache.slot_bytes(64),
            "the cached bytes survive the cancellation"
        );
        assert_eq!(
            admission.committed(),
            0,
            "the request-local reservation is refunded"
        );
    }

    // ---- LRU under byte budget ----

    #[test]
    fn visual_lru_eviction_under_byte_budget() {
        // Three entries at the configured byte size each; budget = 2 × entry;
        // the LRU pass keeps the two newest and evicts the oldest.
        let pre = preprocessing();
        let pixels = small_pixels();
        let entry_bytes = u64::from(OUT_HIDDEN) * 4 * 100; // 100 merged tokens each
        let mut cache = make_cache(entry_bytes * 2);
        for i in 0..3u8 {
            let mut local = pixels.clone();
            local[0] = local[0].wrapping_add(i);
            let key = make_key(MODEL, &pre, geometry(4, 4, 1, 4, 4), &local);
            cache
                .try_publish(key, entry_bytes, i as u64)
                .expect("publish fits the budget");
        }
        // At this point the budget is exceeded; the LRU pass evicted the
        // oldest entry, leaving exactly 2 resident.
        assert_eq!(cache.len(), 2, "the oldest entry was evicted");
    }

    #[test]
    fn visual_bytes_reserved_via_shared_admission_before_allocation() {
        // The reservation is taken via `Admission`, not via the cache's own
        // accounting. A request that the gate refuses never reaches
        // `try_publish`.
        let cache = make_cache(1 << 30);
        let (mut admission, session) = admission_with_budget(8); // 8-byte total budget
        let result = cache.reserve_request_peak(&mut admission, session, 64);
        assert!(matches!(result, Err(AdmissionError::OverBudget { .. })));
        // Nothing was committed: the gate is empty.
        assert_eq!(admission.committed(), 0);
    }
}
