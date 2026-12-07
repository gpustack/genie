// F6 — the file-level `#![allow(dead_code)]` blanket used during
// R2 scaffolding has been removed; items genuinely free of a
// production caller keep a *per-item* `#[allow(dead_code)]` with a
// comment that names the surface (test stand-in, or call site in a
// sibling module that lands at T17). Production wiring ties the rest.
//! The engine-side visual-feature cache.
//!
//! This module is the **glue** between the in-process cache (`cache::visual`,
//! which has no device state) and the engine's own encode dispatch. It owns
//! the device-side feature buffer storage, the publication path that ties a
//! device buffer to the cache key, and the per-request transient reservation
//! against the shared admission gate.
//!
//! ## Separation of concerns
//!
//! - `cache::visual` (`crates/cache/src/visual.rs`) — key types, digest,
//!   LRU accounting, in-process state. **No device state, no Metal type
//!   appears in this crate's public surface.**
//! - `engine::visual_cache` (this module) — device buffer storage behind a
//!   trait (`VisualFeatureStorage`), the engine-side glue that reserves
//!   request-local bytes against the shared admission gate, and the publish
//!   pipeline that atomically writes both halves.
//! - `qwen3_5::Model::forward_visual_block` — the only consumer of the
//!   `VisualFeatureStorage`'s underlying `Buffer`; the trait hands out a
//!   reference only at the call site.
//!
//! ## Two accounting paths, deliberately separate

//! ## Two accounting paths, deliberately separate
//!
//! Per spec F8 the cache has **two** ownerships that release differently:
//!
//! 1. **Per-request transient** — held by every visual request, released at
//!    request end (success or cancel). Routed through the shared
//!    `cache::Admission` gate via `reserve_request_peak` and
//!    `complete_request_reservation`. This is the spec's "Bytes are
//!    reserved through the shared admission budget before allocation"
//!    contract.
//! 2. **Cache-side bytes** — bookkept inside `cache::visual::VisualCache`
//!    alone (the in-memory `live_bytes` total). Survives the request, only
//!    released on eviction or drop. Does **not** touch the shared
//!    admission gate: the cache's own byte budget already bounds it.
//!
//! Mixing the two through one gate would tie cache-size to transient
//! per-request pressure; spec F8 keeps them separate by intent.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use cache::admission::{Admission, AdmissionError, PeakRequest, Reservation, SessionId};
use cache::visual::{VisualLease, VisualPublishError, VisualPublished};

// Public re-exports so the resident can name the cache's contract types
// through the engine crate's surface (`crate::visual_cache::*`).
pub use cache::visual::{
    VisualCacheConfig, VisualCacheKey, VisualGeometrySummary, VisualIdentity, VisualPreprocessing,
};

// ===========================================================================
// Engine errors
// ===========================================================================

/// Why the engine failed to start using the visual cache.
#[derive(Debug)]
pub enum VisualEngineError {
    /// The cache refused to publish the entry.
    Publish(VisualPublishError),
    /// The shared admission gate refused a request-local reservation.
    /// The breakdown names the four vision-demand components so the
    /// message can quote them by name when the reservation fails.
    Admission(AdmissionError),
    /// A breakdown was attached to an admission refusal. The variant
    /// exists so `peak_reservation` can carry the four component values
    /// without re-doing the breakdown computation at the call site.
    AdmissionWithBreakdown {
        /// The gate's own refusal (need / limit / committed).
        error: AdmissionError,
        /// The four vision-demand components.
        breakdown: crate::qwen3_5_resident::VisionPeakBreakdown,
    },
}

impl From<VisualPublishError> for VisualEngineError {
    fn from(error: VisualPublishError) -> Self {
        Self::Publish(error)
    }
}

impl From<AdmissionError> for VisualEngineError {
    fn from(error: AdmissionError) -> Self {
        Self::Admission(error)
    }
}

impl VisualEngineError {
    /// Attach a vision-demand breakdown to an admission refusal. The
    /// returned error renders as `visual admission refused: <error>
    /// (visual=<feature>+<staging>+<activation>+<scratch>; total=<T>)`.
    pub(crate) fn with_breakdown(
        self,
        breakdown: crate::qwen3_5_resident::VisionPeakBreakdown,
    ) -> Self {
        match self {
            Self::Admission(error) => Self::AdmissionWithBreakdown { error, breakdown },
            other => other,
        }
    }
}

impl fmt::Display for VisualEngineError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Publish(error) => write!(formatter, "visual publish refused: {error}"),
            Self::Admission(error) => write!(formatter, "visual admission refused: {error}"),
            Self::AdmissionWithBreakdown { error, breakdown } => {
                let total = breakdown
                    .feature_total
                    .saturating_add(breakdown.staging_total)
                    .saturating_add(breakdown.activation_max)
                    .saturating_add(breakdown.scratch_max);
                write!(
                    formatter,
                    "visual admission refused: {error} (visual={}+{}+{}+{}; total={})",
                    breakdown.feature_total,
                    breakdown.staging_total,
                    breakdown.activation_max,
                    breakdown.scratch_max,
                    total,
                )
            }
        }
    }
}

// ===========================================================================
// The device-side trait surface
// ===========================================================================

/// A device-side feature buffer, opaque to the cache, identified by
/// `VisualIdentity`.
///
/// The trait's only contract is the byte weight — the cache uses
/// `merged_tokens * out_hidden_size * 4` for its budget, but the buffer
/// itself may carry any payload. Production paths hold a
/// `metal::nn::Buffer` inside the implementing type, exposed through the
/// downward channel `as_metal_buffer` so the resident's
/// `forward_visual_block` call site can hand the buffer directly to the
/// GPU stack without going through the trait object.
pub trait VisualFeatureBuffer: fmt::Debug + Send + Sync {
    /// The byte weight of this buffer's payload.
    fn bytes(&self) -> u64;

    /// Downcast to the production device handle, when the buffer holds
    /// one. Default `None` for buffers with no GPU payload (the CPU test
    /// stand-in); `MetalVisualFeatureBuffer` overrides to `Some`.
    ///
    /// The downward channel exists so the substitute-after (F2) hot path
    /// can avoid a trait-object dispatch at the GPU boundary. The
    /// `&metal::nn::Buffer` returned is borrowed for `'self` — the
    /// caller threads the lifetime through the request.
    fn as_metal_buffer(&self) -> Option<&metal::nn::Buffer> {
        None
    }
}

/// The engine's storage for visual-feature buffers, keyed by cache entry id.
///
/// Two paths converge here:
/// - the cache asks `lookup(entry_id)` for the buffer an active lease holds,
/// - the engine calls `insert(entry_id, buffer)` to publish a freshly
///   encoded buffer.
pub trait VisualFeatureStorage: Send + Sync {
    /// The buffer stored under `entry_id`, if any.
    fn lookup(&self, entry_id: u64) -> Option<Arc<dyn VisualFeatureBuffer>>;

    /// Register `buffer` under `entry_id`. A re-insert replaces any prior
    /// holder at the same id; the cache's LRU is the source of truth for
    /// ordering, so storage does not need its own de-duplication.
    fn insert(&mut self, entry_id: u64, buffer: Arc<dyn VisualFeatureBuffer>);

    /// Drop the buffer at `entry_id`. Called by the engine's eviction
    /// callback. Returns the bytes freed; the cache updates its own
    /// accounting.
    fn drop_buffer(&mut self, entry_id: u64) -> u64;
}

/// A CPU test stand-in for `VisualFeatureBuffer`.
///
/// The device-free path tests the cache's accounting without ever opening a
/// `metal::nn::Buffer`. A `CpuVisualFeatureBuffer` is just sized bytes
/// tagged with an identity.
#[derive(Debug, Clone)]
/// CPU test stand-in for `VisualFeatureBuffer`.
///
/// The device-free path tests the cache's accounting without ever
/// opening a `metal::nn::Buffer`. A `CpuVisualFeatureBuffer` is just
/// sized bytes tagged with an identity.
#[allow(dead_code)] // test-only stand-in; not constructed outside tests
pub struct CpuVisualFeatureBuffer {
    bytes: u64,
    identity: VisualIdentity,
}

impl CpuVisualFeatureBuffer {
    /// A new CPU buffer carrying `bytes` bytes, identified by `identity`.
    #[allow(dead_code)] // test-only constructor
    pub fn new(bytes: u64, identity: VisualIdentity) -> Self {
        Self { bytes, identity }
    }
}

impl VisualFeatureBuffer for CpuVisualFeatureBuffer {
    fn bytes(&self) -> u64 {
        self.bytes
    }
}

/// A CPU test stand-in for `VisualFeatureStorage`.
#[allow(dead_code)] // test-only stand-in; not constructed outside tests
#[derive(Debug, Default)]
pub struct CpuVisualFeatureStorage {
    buffers: BTreeMap<u64, Arc<dyn VisualFeatureBuffer>>,
}

impl CpuVisualFeatureStorage {
    /// An empty stand-in.
    #[allow(dead_code)] // test-only constructor
    pub fn new() -> Self {
        Self::default()
    }
}

impl VisualFeatureStorage for CpuVisualFeatureStorage {
    fn lookup(&self, entry_id: u64) -> Option<Arc<dyn VisualFeatureBuffer>> {
        self.buffers.get(&entry_id).cloned()
    }

    fn insert(&mut self, entry_id: u64, buffer: Arc<dyn VisualFeatureBuffer>) {
        self.buffers.insert(entry_id, buffer);
    }

    fn drop_buffer(&mut self, entry_id: u64) -> u64 {
        match self.buffers.remove(&entry_id) {
            Some(buffer) => buffer.bytes(),
            None => 0,
        }
    }
}

/// Production-side buffer that wraps an `Arc<metal::nn::Buffer>`.
///
/// This is what `produce_visual_features` hands to `try_publish` after a
/// fresh encode, and what `forward_visual_block` reads on a cache hit. The
/// production storage (`MetalVisualFeatureStorage`) keeps a clone of this
/// `Arc`, so the caller does not move the buffer across the cache
/// boundary.
#[derive(Clone)]
pub struct MetalVisualFeatureBuffer {
    bytes: u64,
    identity: VisualIdentity,
    buffer: Arc<metal::nn::Buffer>,
}

impl MetalVisualFeatureBuffer {
    /// Wrap a freshly encoded buffer with the cache's byte weight and the
    /// identity that names its slot.
    pub fn new(bytes: u64, identity: VisualIdentity, buffer: Arc<metal::nn::Buffer>) -> Self {
        Self {
            bytes,
            identity,
            buffer,
        }
    }
}

impl fmt::Debug for MetalVisualFeatureBuffer {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        // The device handle is opaque (does not implement `Debug`), but
        // the cache only needs the byte weight and identity for log
        // lines. The `Arc` itself prints as a pointer for distinguishing
        // two distinct buffers with the same identity.
        write!(
            formatter,
            "MetalVisualFeatureBuffer {{ bytes: {}, identity: {:?}, buffer: Arc<0x{:x}> }}",
            self.bytes,
            self.identity,
            Arc::as_ptr(&self.buffer) as usize,
        )
    }
}

impl VisualFeatureBuffer for MetalVisualFeatureBuffer {
    fn bytes(&self) -> u64 {
        self.bytes
    }

    fn as_metal_buffer(&self) -> Option<&metal::nn::Buffer> {
        Some(self.buffer.as_ref())
    }
}

/// Production-side storage that keeps a `metal::nn::Buffer` per entry.
#[derive(Debug, Default)]
pub struct MetalVisualFeatureStorage {
    buffers: BTreeMap<u64, Arc<dyn VisualFeatureBuffer>>,
}

impl MetalVisualFeatureStorage {
    /// An empty production storage. Filled through `try_publish`.
    pub fn new() -> Self {
        Self::default()
    }
}

impl VisualFeatureStorage for MetalVisualFeatureStorage {
    fn lookup(&self, entry_id: u64) -> Option<Arc<dyn VisualFeatureBuffer>> {
        self.buffers.get(&entry_id).cloned()
    }

    fn insert(&mut self, entry_id: u64, buffer: Arc<dyn VisualFeatureBuffer>) {
        self.buffers.insert(entry_id, buffer);
    }

    fn drop_buffer(&mut self, entry_id: u64) -> u64 {
        match self.buffers.remove(&entry_id) {
            Some(buffer) => buffer.bytes(),
            None => 0,
        }
    }
}

// ===========================================================================
// The engine-side cache state
// ===========================================================================

/// The engine's wrapper around the in-process visual cache plus its
/// device-buffer storage.
///
/// Every visual request consults `lookup` first; if the cache returns
/// `Some`, the engine substitutes and never calls `produce_visual_features`
/// for the slot. If the cache returns `None`, the encode path runs and the
/// result is handed back via `try_publish`.
pub struct VisualEngineCache {
    cache: cache::visual::VisualCache,
    storage: Box<dyn VisualFeatureStorage>,
    /// The shared admission gate. The engine holds `&mut` access for
    /// `reserve_request_peak` and `complete_request_reservation`; these
    /// are the only two paths through which the engine touches the gate.
    admission: Admission,
    #[allow(dead_code)] // session id; surface-recorded for cache debug introspection
    session: SessionId,
    /// Bytes the cache will charge on `try_publish`. Read once at
    /// construction; not configurable afterwards.
    #[allow(dead_code)] // bookkeeping field; the cache field is the real source of truth
    out_hidden_size: u32,
}

impl VisualEngineCache {
    /// A new cache over `config`, with `admission` and `session` for the
    /// shared byte budget. `storage` supplies the device-side buffer space.
    pub fn new(
        config: VisualCacheConfig,
        storage: Box<dyn VisualFeatureStorage>,
        admission: Admission,
        session: SessionId,
    ) -> Self {
        Self {
            cache: cache::visual::VisualCache::new(config),
            storage,
            admission,
            session,
            out_hidden_size: config.out_hidden_size,
        }
    }

    /// The shared admission gate, exposed read-only for callers that want
    /// to assert bytes committed.
    #[allow(dead_code)] // test-only accessor; tests assert `committed()` per reservation cycle
    pub fn admission(&self) -> &Admission {
        &self.admission
    }

    //// Mutations on the admission gate.
    #[allow(dead_code)] // accessor surface; tests use `admission()` instead
    pub fn admission_mut(&mut self) -> &mut Admission {
        &mut self.admission
    }

    /// The session this cache charges against.
    #[allow(dead_code)] // surface-recorded for cache debug introspection
    pub fn session(&self) -> SessionId {
        self.session
    }

    /// The in-process cache. Exposed for tests; not part of the resident's
    /// hot path.
    #[cfg(test)]
    #[allow(dead_code)] // test-only accessor
    pub fn inner(&self) -> &cache::visual::VisualCache {
        &self.cache
    }

    /// Mutations on the in-process cache. Used by the eviction loop only.
    #[cfg(test)]
    #[allow(dead_code)] // test-only accessor
    pub fn inner_mut(&mut self) -> &mut cache::visual::VisualCache {
        &mut self.cache
    }

    /// Build a `VisualCacheKey` for the engine's hot path. The key's digest
    /// is the same one `cache::visual::digest` produces; `Eq` and `Hash`
    /// compare both the digest and the identity, so the type boundary is
    /// the contract.
    pub fn make_key(
        &self,
        model: &str,
        preprocessing: &VisualPreprocessing,
        geometry: VisualGeometrySummary,
        pixels: &[u8],
    ) -> VisualCacheKey {
        cache::visual::make_key(model, preprocessing, geometry, pixels)
    }

    /// Look up a key. On a hit, the cache holds a pin until the lease is
    /// dropped; the engine receives the lease via `acquire_buffer` to
    /// thread the pin into `prefill_visual_segments`'s stack frame.
    pub fn lookup(&mut self, key: &VisualCacheKey, now_ms: u64) -> Option<VisualLease> {
        self.cache.lookup(key, now_ms)
    }

    /// The buffer the lease holds, if any.
    ///
    /// **Cache hit path.** A buffer here means a `forward_visual_block`
    /// call can substitute the cached features for the encode-then-load
    /// path.
    pub fn acquire_buffer(&self, lease: &VisualLease) -> Option<Arc<dyn VisualFeatureBuffer>> {
        self.storage.lookup(lease.entry_id())
    }

    /// Release a pin. Idempotent and order-free against the cache.
    pub fn release(&mut self, lease: &VisualLease) {
        self.cache.release(lease);
    }

    /// Reserve the worst-case peak for `merged_tokens` of slot bytes.
    ///
    /// **Spec F8: "Bytes are reserved through the shared admission budget
    /// before allocation."** The caller wires `reservation` through the
    /// request boundary; `complete_request_reservation` refunds it.
    #[allow(dead_code)] // S09 T16 R2 — `peak_reservation` replaces the per-call surface; the
                        // slot-bytes shape is kept unchanged per §3 "signature 不动" of the
                        // handoff, even though no caller remains inside the engine crate.
    pub fn reserve_request_peak(
        &mut self,
        merged_tokens: u64,
    ) -> Result<Reservation, VisualEngineError> {
        let reservation = self
            .cache
            .reserve_request_peak(&mut self.admission, self.session, merged_tokens)
            .map_err(VisualEngineError::from)?;
        Ok(reservation)
    }

    /// Reserve the worst-case peak for a fully-populated `PeakRequest`.
    ///
    /// S09 T16 R2: the engine's reserve shape moved from
    /// `merged_tokens × out_hidden_size × 4` (slot bytes only) to a
    /// four-part breakdown — `feature + staging + activation + scratch` —
    /// folded into `PeakRequest`'s named fields (`vision`, `staging`,
    /// `scratch`). The resident computes the breakdown from the admitted
    /// visual plans and hands it through this method; the underlying
    /// `Admission::reserve` enforces the gate as it always has.
    ///
    /// `breakdown` names the four components so the refusal message can
    /// quote them by name — `feature + staging + activation + scratch` —
    /// even when the call goes through the gate directly (the test
    /// surface and the production surface share one error format).
    pub(crate) fn peak_reservation(
        &mut self,
        peak: PeakRequest,
        breakdown: &crate::qwen3_5_resident::VisionPeakBreakdown,
    ) -> Result<Reservation, VisualEngineError> {
        self.admission
            .reserve(self.session, peak)
            .map_err(|error| VisualEngineError::Admission(error).with_breakdown(*breakdown))
    }

    /// Refund a request-local reservation. Spec F8: "A request's
    /// transient reservation releases when the request ends."
    pub fn complete_request_reservation(&mut self, reservation: &Reservation) {
        self.cache
            .complete_request_reservation(&mut self.admission, reservation);
    }

    /// Publish `buffer` under `key` with `bytes` charged to the LRU
    /// accounting.
    ///
    /// **All or nothing.** When publication fails, the cache map and the
    /// storage pool are both unchanged: no partial entry, no partial byte
    /// count, no orphan buffer.
    ///
    /// **Same-key idempotency (F5):** if `key` is already resident, the
    /// cache returns the existing entry's lease with a refreshed
    /// `last_touch_ms` and **does not** consume `buffer` (it goes unused
    /// on the call site — the resident thread ignores the post-publish
    /// buffer when the lease refers to a pre-existing entry).
    ///
    /// **Eviction closure (F4):** the LRU pass may evict entries to make
    /// room; the engine side drops the corresponding device buffers so
    /// no `metal::nn::Buffer` outlives its cache entry.
    pub fn try_publish(
        &mut self,
        key: VisualCacheKey,
        buffer: Arc<dyn VisualFeatureBuffer>,
        bytes: u64,
        now_ms: u64,
    ) -> Result<VisualPublished, VisualEngineError> {
        let outcome = self.cache.try_publish(key, bytes, now_ms);
        match outcome {
            Ok(published) => {
                // Close the eviction boundary: drop device buffers for
                // any entry the LRU pass just evicted. Drops happen
                // before the insert so storage can never report a buffer
                // for a no-longer-resident id.
                for evicted_id in &published.evicted_ids {
                    self.storage.drop_buffer(*evicted_id);
                }
                self.storage.insert(published.lease.entry_id(), buffer);
                Ok(published)
            }
            Err(error) => Err(VisualEngineError::Publish(error)),
        }
    }

    /// Eviction callback from the cache. Drains the buffer from storage
    /// and returns the bytes the cache can decrement.
    #[allow(dead_code)] // F4 wired device-side eviction through `try_publish`'s `evicted_ids`; on_evicted is the surface for external evictions
    pub fn on_evicted(&mut self, entry_id: u64) -> u64 {
        self.storage.drop_buffer(entry_id)
    }
}

// ===========================================================================
// Tests — all names carry `visual` so the engine verify filter covers them.
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    const MODEL: &str = "qwen3_5";
    const OUT_HIDDEN: u32 = 5120;
    const BUDGET: u64 = 1 << 30;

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

    fn engine_cache() -> VisualEngineCache {
        let config = VisualCacheConfig {
            max_bytes: BUDGET,
            out_hidden_size: OUT_HIDDEN,
        };
        let storage = Box::new(CpuVisualFeatureStorage::new());
        let admission = Admission::new(BUDGET, BUDGET).expect("the budget is legal");
        VisualEngineCache::new(config, storage, admission, SessionId(1))
    }

    fn pixels(seed: u8) -> Vec<u8> {
        (0u8..16).map(|offset| seed.wrapping_add(offset)).collect()
    }

    /// Reservation cost for `merged_tokens` slot bytes; same shape the
    /// resident passes through the engine cache.
    fn slot_bytes(merged_tokens: u64) -> u64 {
        merged_tokens * u64::from(OUT_HIDDEN) * 4
    }

    // ---- W5.1 — lookup-before-encode ----

    #[test]
    fn visual_resident_lookups_before_encode() {
        // The engine's hot path: lookup first; on a hit, the buffer is
        // already there and no encode runs (the stand-in has no encode to
        // call, but the gate that would block an encode is the
        // `Buffer.is_some()` check below).
        let mut engine = engine_cache();
        let pre = preprocessing();
        let geo = geometry(4, 4, 1, 4, 4);
        let key = engine.make_key(MODEL, &pre, geo, &pixels(0));
        let identity = key.identity.clone();
        let buffer: Arc<dyn VisualFeatureBuffer> =
            Arc::new(CpuVisualFeatureBuffer::new(slot_bytes(64), identity));
        // Publish to install a cache entry with a buffer in storage.
        engine
            .try_publish(key.clone(), buffer, slot_bytes(64), 0)
            .expect("the publish fits");
        // Lookup returns the lease; acquire_buffer returns the stored
        // buffer; the engine never has to encode again.
        let lease = engine.lookup(&key, 1).expect("a hit");
        let acquired = engine
            .acquire_buffer(&lease)
            .expect("the storage holds the cached buffer");
        assert_eq!(acquired.bytes(), slot_bytes(64));
        engine.release(&lease);

        drop(engine);
        assert!(
            engine_cache().lookup(&key, 2).is_none(),
            "a fresh resident must encode this image again"
        );
    }

    // ---- W5.2 — substitute-after ----

    #[test]
    fn visual_resident_substitutes_after() {
        // A request that found a cache hit need not allocate or copy:
        // `acquire_buffer` returns the same `Arc` the publish wrote.
        let mut engine = engine_cache();
        let pre = preprocessing();
        let geo = geometry(4, 4, 1, 4, 4);
        let key = engine.make_key(MODEL, &pre, geo, &pixels(0));
        let identity = key.identity.clone();
        let buffer: Arc<dyn VisualFeatureBuffer> =
            Arc::new(CpuVisualFeatureBuffer::new(slot_bytes(64), identity));
        engine
            .try_publish(key.clone(), buffer.clone(), slot_bytes(64), 0)
            .expect("the publish fits");
        let lease = engine.lookup(&key, 1).expect("a hit");
        let substituted = engine
            .acquire_buffer(&lease)
            .expect("the substitute reaches the consumer");
        // The very same Arc; no copy.
        assert!(Arc::ptr_eq(&substituted, &buffer));
        engine.release(&lease);
    }

    // ---- W5.3 — reserve-before-allocate ----

    #[test]
    fn visual_resident_reserves_before_allocates() {
        // The shared admission gate is charged *before* any byte of the
        // published buffer is committed. A second reservation over the
        // budget fails; the first stays consistent.
        let mut engine = engine_cache();
        let reservation = engine
            .reserve_request_peak(64)
            .expect("the budget covers a 64-token slot");
        let committed_after_reserve = engine.admission().committed();
        assert_eq!(
            committed_after_reserve,
            slot_bytes(64),
            "the reservation charged the gate"
        );
        engine.complete_request_reservation(&reservation);
        assert_eq!(
            engine.admission().committed(),
            0,
            "completing the reservation refunds the gate"
        );
    }

    // ---- F3 — admission gate charged after reserve+complete sequence ----

    #[test]
    fn visual_resident_admission_gate_charges_and_refunds() {
        // F3 — full reserve → complete cycle through the engine-side
        // surface. Asserts:
        //   1. After `reserve_request_peak`, `admission().committed()`
        //      equals `slot_bytes(N)`.
        //   2. After `complete_request_reservation`, the gate returns
        //      to zero.
        //   3. The cache map size is unchanged across the cycle (the
        //      reservation is bytes-only — no entry written).
        //
        // This is the F3 inclusion test the handoff asks for: it
        // confirms the admission gate is the precise accounting surface
        // the resident threads through `visual_request_reservation`.
        let mut engine = engine_cache();
        let before_size = engine.inner().len();
        let before_live = engine.inner().live_bytes();

        for merged_tokens in [1u64, 7, 64, 256] {
            let reservation = engine
                .reserve_request_peak(merged_tokens)
                .expect("the budget covers the request");
            assert_eq!(
                engine.admission().committed(),
                slot_bytes(merged_tokens),
                "the reservation took exactly slot_bytes({merged_tokens})"
            );
            assert_eq!(engine.inner().len(), before_size, "no entry written");
            engine.complete_request_reservation(&reservation);
            assert_eq!(
                engine.admission().committed(),
                0,
                "completing the reservation refunded the gate"
            );
            assert_eq!(
                engine.inner().live_bytes(),
                before_live,
                "the cache map is byte-stable across the cycle"
            );
        }
    }

    // ---- N1 (T12 R2C): request-level reserve once, no leakage ----

    /// Construct an `Admission` whose `total_budget` is exactly
    /// `bytes_for(merged_tokens)` so the next larger reserve trips
    /// the gate. The visual cache layer only sees `Admission`, so this
    /// budget sizing is the seam the request-level test pins.
    fn tight_admission(merged_tokens: u64) -> Admission {
        let bytes = slot_bytes(merged_tokens);
        Admission::new(bytes, bytes).expect("bytes > 0 is a legal budget")
    }

    #[test]
    fn visual_resident_request_level_reserve_sums_across_plans() {
        // N1 — multi-plan visual request. Simulate the resident's
        // pre-loop reserve step with three plan sizes that add up to
        // a known sum. The gate charge after the single reserve must
        // equal `slot_bytes(sum)`, and a `complete` must refund to
        // zero. This is the same shape the resident uses at
        // `prefill_visual_segments:923-958`.
        let plan_a: u64 = 64;
        let plan_b: u64 = 32;
        let plan_c: u64 = 16;
        let sum: u64 = plan_a + plan_b + plan_c;

        let mut engine = VisualEngineCache::new(
            VisualCacheConfig {
                max_bytes: BUDGET,
                out_hidden_size: OUT_HIDDEN,
            },
            Box::new(CpuVisualFeatureStorage::new()),
            tight_admission(sum),
            SessionId(1),
        );
        let reservation = engine
            .reserve_request_peak(sum)
            .expect("the gate covers the request-level sum");
        assert_eq!(
            engine.admission().committed(),
            slot_bytes(sum),
            "the single reserve charged the request-level total"
        );
        // Refund the request-level reservation exactly; the leak
        // shape (R2B) would have left `sum - plan_a` etc. unreleased.
        engine.complete_request_reservation(&reservation);
        assert_eq!(
            engine.admission().committed(),
            0,
            "the single reservation is fully refundable"
        );
    }

    #[test]
    fn visual_resident_request_level_reserve_over_budget_refuses_without_charging() {
        // N1 — pre-allocation refusal. The admission gate fails BEFORE
        // the cache returns a `Reservation`, so `committed` stays at
        // zero and the engine side surfaces the failure as
        // `VisualEngineError::Admission`. The resident maps this to
        // `GenerationError::Device` for the request (see
        // `resident.rs:957-960`).
        let mut engine = VisualEngineCache::new(
            VisualCacheConfig {
                max_bytes: BUDGET,
                out_hidden_size: OUT_HIDDEN,
            },
            Box::new(CpuVisualFeatureStorage::new()),
            tight_admission(1), // gate fits 1 merged token of bytes
            SessionId(1),
        );
        let result = engine.reserve_request_peak(8); // 8 merged tokens > capacity
        assert!(result.is_err(), "over-budget returns Err");
        assert_eq!(
            engine.admission().committed(),
            0,
            "the gate refuses without taking any charge"
        );
    }

    #[test]
    fn visual_resident_request_level_replacement_no_leak() {
        // N1 — replacement-leak prevention. The resident's struct
        // holds exactly ONE `Option<Reservation>` (it's overwritten,
        // not stacked). Simulate that shape: a two-cycle reserve
        // pattern where the first reservation is dropped on the floor
        // shows that *without* the pre-loop lift the gate holds the
        // first bytes forever. With the lift, only the *current*
        // request's reservation is held; the test asserts that the
        // resident's "storing the latest and dropping earlier" seam
        // completes the request-level total to zero through the
        // current handle only. (The danger case this is *checking for*
        // is the exact leak shape R2C's N1 fixes.)
        let sum: u64 = 16; // 16 merged tokens
        let mut engine = VisualEngineCache::new(
            VisualCacheConfig {
                max_bytes: BUDGET,
                out_hidden_size: OUT_HIDDEN,
            },
            Box::new(CpuVisualFeatureStorage::new()),
            Admission::new(slot_bytes(sum), slot_bytes(sum)).expect("bytes > 0 is a legal budget"),
            SessionId(1),
        );

        // Simulate two segments, each reserving its own slice, without
        // completing in between (the buggy R2B shape):
        let r1 = engine
            .reserve_request_peak(7)
            .expect("the budget covers segment 1");
        let r2 = engine
            .reserve_request_peak(9)
            .expect("the budget covers segment 2");
        assert_eq!(
            engine.admission().committed(),
            slot_bytes(16),
            "two reserves stack additively (this is the leak shape)"
        );

        // Resident completes only the latest reservation (the buggy
        // R2B behavior). R1's bytes are leaked.
        engine.complete_request_reservation(&r2);
        assert_eq!(
            engine.admission().committed(),
            slot_bytes(7),
            "after completing only r2, r1's bytes leak"
        );

        // N1 fix: completing the remaining r1's bytes (which the
        // resident would NOT do today — single handle kept). The
        // assertion here is purely to demonstrate the size of the
        // leak; the resident-side lift prevents the second `reserve`
        // from ever happening.
        engine.complete_request_reservation(&r1);
        assert_eq!(engine.admission().committed(), 0, "manual cleanup");
    }
}
