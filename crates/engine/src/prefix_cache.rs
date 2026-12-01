//! The hot prefix cache, wired to the model and to the resident engine.
//!
//! The cache crate owns the radix tree, the leases and the fences. This module
//! owns everything around it: the namespace identity, the byte arithmetic, the
//! budget, and the ordering rules that keep a restore from being a partial one.
//!
//! Three rules run through the whole module.
//!
//! *A restore is two tracks or it is nothing.* The key-value track reaches as
//! far as the matched pages do, but the recurrent track only reaches as far as
//! the last complete checkpoint, and the gap between them has to be run. A
//! request that restored only its key-value pages would have a recurrent state
//! shallower than the pages beside it, which is not a fast path, it is a wrong
//! one.
//!
//! *The last prompt token is this request's.* Both the match and the store depth
//! stop one token short of the prompt, because that token still has to run
//! through this request's sampler to produce its first generated token.
//!
//! *A reservation lives as long as its payload.* Retained pages are covered by
//! one standing reservation held for the life of the cache, and a request's own
//! transient bytes are released only once those bytes are gone.

use cache::admission::{Admission, AdmissionError, PeakRequest, Reservation, SessionId};
use cache::cold::{ColdConfig, ColdError, ColdEvent, ColdRestore, ColdTier};
use cache::evict::{GcReport, Stats};
use cache::fence::Fence;
use cache::page::{Page, PageBacking, PageRef};
use cache::restore::{GatedDelta as CacheGatedDelta, Restore, Snapshot};
use cache::tree::Inserted;
use cache::PrefixCache as CacheTree;
use cache::{CacheConfig, ConfigError, Namespace, PrefixLease};
use metal::kv_pool::{KvFormat, PhysicalPage};
use qwen3_5::model::Model;
use qwen3_5::prefix::{self, GatedDelta, StateLayout};
use qwen3_5::CachedStateFormat;
use std::any::Any;
use std::path::PathBuf;
use std::sync::Arc;

/// Zero-copy [`PageBacking`] adapter holding a Metal [`PhysicalPage`] from
/// [`metal::kv_pool::KvPagePool`].
///
/// Storing this inside a [`cache::page::Page`] lets the radix tree retain GPU
/// KV pages without copying bytes, lets prefix hits attach the same physical
/// slot directly into a request's GPU page table, and lets the Cold Tier stream
/// the unified-memory slice straight to disk. Dropping the last reference frees
/// the physical slot back to the pool.
#[derive(Debug)]
struct PhysicalPageBacking(Arc<PhysicalPage>);

impl PageBacking for PhysicalPageBacking {
    fn len(&self) -> usize {
        self.0.len()
    }

    fn as_bytes(&self) -> &[u8] {
        self.0.as_bytes()
    }

    fn slot_id(&self) -> Option<u32> {
        Some(self.0.slot_id())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Why the prefix cache could not be built or used.
#[derive(Debug)]
pub enum PrefixCacheError {
    /// The cache's own configuration was refused.
    Config(ConfigError),
    /// The page size, hot budget or salt this caller asked for is not usable.
    Configuration {
        /// Which part of the configuration was refused.
        what: &'static str,
        /// Why it was refused.
        reason: String,
    },
    /// The byte budget could not carry even the pages one request would store.
    BudgetBelowOnePrefix {
        /// The hot budget that was asked for.
        hot_bytes: u64,
        /// What one stored prefix costs.
        store_bytes: u64,
    },
    /// The gate could not hold the standing reservation for retained pages.
    RetainedRefused(AdmissionError),
    /// A store would have pushed the tree past the budget the standing
    /// reservation covers.
    OverBudget {
        /// What the tree holds now.
        live: u64,
        /// What this store would add.
        incoming: u64,
        /// The ceiling on what the tree may hold.
        budget: u64,
    },
    /// The cache crate refused a read or a write.
    Cache(cache::CacheError),
    /// The cold tier refused a read or a write.
    Cold(ColdError),
    /// The model-side state could not be moved.
    State(qwen3_5::StateError),
    /// A snapshot blob did not divide into this model's own shapes.
    Codec(CodecError),
}

impl std::fmt::Display for PrefixCacheError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Config(error) => write!(formatter, "the cache configuration is refused: {error}"),
            Self::Configuration { what, reason } => {
                write!(formatter, "the {what} is refused: {reason}")
            }
            Self::BudgetBelowOnePrefix {
                hot_bytes,
                store_bytes,
            } => write!(
                formatter,
                "a {hot_bytes} byte hot budget cannot hold the {store_bytes} bytes one \
                 stored prefix needs"
            ),
            Self::RetainedRefused(error) => {
                write!(
                    formatter,
                    "the gate refused this cache's charge: {error}. That is either the \
                     standing charge for the retained pages, taken when the cache is \
                     built, or a request's transient peak, taken while it serves one"
                )
            }
            Self::Cache(error) => {
                write!(formatter, "the prefix cache refused an operation: {error}")
            }
            Self::Cold(error) => {
                write!(formatter, "the cold tier refused an operation: {error}")
            }
            Self::State(error) => write!(formatter, "the model state could not be moved: {error}"),
            Self::Codec(error) => {
                write!(formatter, "the gated-delta snapshot was refused: {error}")
            }
            Self::OverBudget {
                live,
                incoming,
                budget,
            } => write!(
                formatter,
                "storing {incoming} more bytes on top of {live} would pass the {budget} byte \
                 hot budget the standing reservation covers"
            ),
        }
    }
}

impl std::error::Error for PrefixCacheError {}

impl From<cache::CacheError> for PrefixCacheError {
    fn from(error: cache::CacheError) -> Self {
        Self::Cache(error)
    }
}

impl From<ColdError> for PrefixCacheError {
    fn from(error: ColdError) -> Self {
        Self::Cold(error)
    }
}

impl From<qwen3_5::StateError> for PrefixCacheError {
    fn from(error: qwen3_5::StateError) -> Self {
        Self::State(error)
    }
}

impl From<CodecError> for PrefixCacheError {
    fn from(error: CodecError) -> Self {
        Self::Codec(error)
    }
}

impl From<ConfigError> for PrefixCacheError {
    fn from(error: ConfigError) -> Self {
        Self::Config(error)
    }
}

/// The configuration that turns the prefix cache on.
///
/// Every field is chosen by the caller. There is no default anywhere in this
/// struct, because a cache that turns itself on with numbers nobody chose would
/// be a behaviour change that arrived without a decision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixCacheConfig {
    /// Tokens per stored page.
    pub page_size: usize,
    /// Tokens of gated-delta chunk the checkpoint grid aligns to.
    ///
    /// This model advances its gated-delta state one token per forward and has no
    /// chunk loop, so its chunk is one token. Passing anything else would
    /// describe a chunk the model does not have.
    pub gdn_chunk: usize,
    /// The ceiling on what the tree's live pages may hold.
    pub hot_bytes: u64,
    /// How long a page survives without being touched.
    pub ttl_ms: u64,
    /// The gate's total budget, covering retained pages **and** one request's
    /// transient bytes at the same time.
    pub admission_total_bytes: u64,
    /// The gate's per-session ceiling.
    ///
    /// Every request this instance serves is charged to one session, so this
    /// bounds one long-running instance rather than one conversation. A session
    /// per request would let a conversation reset the cap every turn, which is
    /// the property the cap exists to prevent.
    pub admission_session_bytes: u64,
    /// The caller-chosen namespace salt.
    pub salt: String,
    /// Optional Cold Tier SSD directory. When set, the Cold Tier store is
    /// opened automatically using [`Self::cold_disk_quota`] (defaulting to
    /// [`Self::DEFAULT_COLD_DISK_QUOTA`]).
    pub cold_dir: Option<PathBuf>,
    /// Optional Cold Tier disk quota in bytes. Defaults to
    /// [`Self::DEFAULT_COLD_DISK_QUOTA`] (`4 GiB`) when [`Self::cold_dir`] is
    /// set.
    pub cold_disk_quota: Option<u64>,
}

/// The cold tier's settings.
///
/// The tier is opt-in. It is a directory on disk and a quota for it, and a
/// caller that does not want one does not name one.
///
/// This sits beside [`PrefixCacheConfig`] rather than inside it because the
/// cold tier is a different thing from the hot cache: it is not a tree in
/// memory, it is a set of files with their own quota, and turning it on should
/// not change what the hot cache's own numbers mean.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColdCacheConfig {
    /// The directory the tier owns. The tier creates it if it is not there.
    pub root: PathBuf,
    /// The ceiling on what the tier's own files may hold.
    pub disk_quota: u64,
}

impl PrefixCacheConfig {
    /// Default Cold Tier SSD disk quota (`4 GiB`) when `cold_dir` is set
    /// without an explicit `cold_disk_quota`.
    pub const DEFAULT_COLD_DISK_QUOTA: u64 = 4 * 1024 * 1024 * 1024;

    /// A configuration, or the reason it cannot work.
    ///
    /// # Errors
    ///
    /// Refuses a page size or chunk of zero, an empty salt, and a hot budget
    /// too small to hold even one full prefix.
    pub fn validate(&self, layout: &StateLayout) -> Result<(), PrefixCacheError> {
        if self.page_size == 0 {
            return Err(PrefixCacheError::Configuration {
                what: "page size",
                reason: "a page must hold at least one token".to_string(),
            });
        }
        if self.gdn_chunk == 0 {
            return Err(PrefixCacheError::Configuration {
                what: "gated-delta chunk",
                reason: "a chunk must hold at least one token".to_string(),
            });
        }
        if self.salt.is_empty() {
            return Err(PrefixCacheError::Configuration {
                what: "salt",
                reason: "the namespace salt must not be empty".to_string(),
            });
        }
        if let Some(dir) = &self.cold_dir {
            if dir.as_os_str().is_empty() {
                return Err(PrefixCacheError::Configuration {
                    what: "cold tier directory",
                    reason: "the cold tier directory must not be empty".to_string(),
                });
            }
        }
        if self.cold_disk_quota == Some(0) {
            return Err(PrefixCacheError::Configuration {
                what: "cold tier disk quota",
                reason: "the cold tier disk quota must be at least 1 byte".to_string(),
            });
        }
        if self.cold_dir.is_none() && self.cold_disk_quota.is_some() {
            return Err(PrefixCacheError::Configuration {
                what: "cold tier disk quota",
                reason: "cold_disk_quota requires cold_dir to be set".to_string(),
            });
        }
        if self.hot_bytes < store_bytes(layout) {
            return Err(PrefixCacheError::BudgetBelowOnePrefix {
                hot_bytes: self.hot_bytes,
                store_bytes: store_bytes(layout),
            });
        }
        // The retained pages are charged for the whole life of the cache, so the
        // The retained pages are charged for the whole life of the cache, so the
        // gate has to be able to hold them **and** a request's own peak at the
        // same time. Equal would leave the request nothing: a peak above zero
        // would fail the total check every single request.
        if self.admission_total_bytes <= self.hot_bytes {
            return Err(PrefixCacheError::Configuration {
                what: "admission total",
                reason: format!(
                    "the total budget {} leaves no room above the {} bytes of retained \
                     pages once they are charged, so no request's transient peak \
                     could ever be admitted",
                    self.admission_total_bytes, self.hot_bytes
                ),
            });
        }
        if self.admission_session_bytes < self.hot_bytes {
            return Err(PrefixCacheError::Configuration {
                what: "admission session cap",
                reason: format!(
                    "the session cap {} is below the {} bytes of retained pages it has to \
                     carry, so the standing reservation could never be taken",
                    self.admission_session_bytes, self.hot_bytes
                ),
            });
        }
        Ok(())
    }

    /// The cache's own configuration, with the grid this pair implies.
    ///
    /// # Errors
    ///
    /// Returns [`PrefixCacheError::Config`] when the pair has no grid.
    pub fn cache_config(&self) -> Result<CacheConfig, PrefixCacheError> {
        Ok(CacheConfig::new(
            self.page_size,
            self.gdn_chunk,
            self.hot_bytes,
            self.ttl_ms,
        )?)
    }
}

/// How many bytes one stored prefix of the whole context costs.
///
/// Pages plus one complete gated-delta snapshot, which is the largest thing a
/// single request can leave behind.
pub fn store_bytes(layout: &StateLayout) -> u64 {
    (layout.page_bytes() as u64) * (layout.pages() as u64) + (layout.snapshot_bytes() as u64)
}

/// Whether a cold refusal is ordinary back-pressure rather than a fault.
///
/// A prefix shallower than the tier's minimum restore depth, a full queue and
/// a full quota are all the tier saying "not now". They are the tier's
/// ordinary refusals, and a request that met one has still answered.
pub fn cold_refusal_is_ordinary(error: &ColdError) -> bool {
    matches!(
        error,
        ColdError::BelowRestoreDepth { .. }
            | ColdError::QueueFull { .. }
            | ColdError::QueueBytesExceeded { .. }
            | ColdError::QuotaExceeded { .. }
    )
}

/// The cold tier's configuration, carrying the tree's own layout.
///
/// The two tiers are read by the same request, so a payload written under one
/// page size or grid could not be read back under another. The tier's own
/// thresholds — the minimum restore depth, the publication delay, the
/// namespace expiry and the write rate — are the product's, so they are left
/// at their defaults rather than restated here.
fn cold_config(
    settings: &ColdCacheConfig,
    cache: &CacheConfig,
) -> Result<ColdConfig, PrefixCacheError> {
    ColdConfig::builder()
        .persistent_restore()
        .root(settings.root.clone())
        .disk_quota(settings.disk_quota)
        .page_size(cache.page_size())
        .grid(cache.grid())
        .build()
        .map_err(|error| PrefixCacheError::Configuration {
            what: "cold tier configuration",
            reason: error.to_string(),
        })
}

/// The three resident session facts a prefix cache namespace is keyed on.
///
/// The weight component is a digest of the shard bytes themselves and the layout
/// component describes the buffers the model allocated, so neither can be
/// substituted with a path or a model name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NamespaceFacts {
    /// The architecture and layer count from the model's configuration.
    pub model: String,
    /// The digest of the mapped weight bytes.
    pub weights: String,
}

impl NamespaceFacts {
    /// The namespace these facts and a layout name.
    pub fn namespace(&self, layout: &StateLayout, salt: &str) -> Namespace {
        Namespace::new(&self.model, &self.weights, layout.identity()).with_salt(salt)
    }
}

/// The codec that carries a gated-delta snapshot across the boundary.
///
/// The cache holds two flat blobs; the model holds one pair of tensors per
/// layer. This type owns the mapping between them and the rule that a blob of
/// the wrong length is refused before any of it is written back.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GdnCodec {
    layout_identity: String,
    convolution_len: usize,
    recurrent_len: usize,
    layers: Vec<GdnSlice>,
}

/// Where one layer's tensors sit inside a snapshot blob.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GdnSlice {
    /// The layer's position in the gated-delta split.
    pub layer: usize,
    /// Its convolution state's range in the convolution blob.
    pub convolution: std::ops::Range<usize>,
    /// Its recurrent state's range in the recurrent blob.
    pub recurrent: std::ops::Range<usize>,
}

/// Why a snapshot blob could not be decoded into the running model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CodecError {
    /// The convolution blob was not the length this layout's layers need.
    ConvolutionLength { wanted: usize, found: usize },
    /// The recurrent blob was not the length this layout's layers need.
    RecurrentLength { wanted: usize, found: usize },
    /// The snapshot's layer count did not match the model's.
    LayerCount { wanted: usize, found: usize },
    /// The snapshot was written for a different layout.
    LayoutMismatch { wanted: String, found: String },
}

impl std::fmt::Display for CodecError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ConvolutionLength { wanted, found } => write!(
                formatter,
                "the convolution blob holds {found} bytes but this model's gated-delta \
                 layers need {wanted}"
            ),
            Self::RecurrentLength { wanted, found } => write!(
                formatter,
                "the recurrent blob holds {found} bytes but this model's gated-delta \
                 layers need {wanted}"
            ),
            Self::LayerCount { wanted, found } => write!(
                formatter,
                "the snapshot was written for {found} gated-delta layers but this model has {wanted}"
            ),
            Self::LayoutMismatch { wanted, found } => write!(
                formatter,
                "the snapshot was written for layout '{found}', not '{wanted}'"
            ),
        }
    }
}

impl std::error::Error for CodecError {}

impl GdnCodec {
    /// The codec for a layout's gated-delta layers.
    pub fn new(layout: &StateLayout) -> Self {
        let layers = layout
            .delta_layers()
            .iter()
            .enumerate()
            .map(|(layer, _)| {
                let convolution = (layer
                    * (layout.convolution_bytes() / layout.delta_layers().len().max(1)))
                    ..((layer + 1)
                        * (layout.convolution_bytes() / layout.delta_layers().len().max(1)));
                let recurrent = (layer
                    * (layout.recurrent_bytes() / layout.delta_layers().len().max(1)))
                    ..((layer + 1)
                        * (layout.recurrent_bytes() / layout.delta_layers().len().max(1)));
                GdnSlice {
                    layer,
                    convolution,
                    recurrent,
                }
            })
            .collect();

        Self {
            layout_identity: layout.identity(),
            convolution_len: layout.convolution_bytes(),
            recurrent_len: layout.recurrent_bytes(),
            layers,
        }
    }

    /// The layout identity this codec decodes for.
    pub fn layout_identity(&self) -> &str {
        &self.layout_identity
    }

    /// How many gated-delta layers this codec covers.
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Where each layer's tensors sit in the blobs.
    pub fn slices(&self) -> &[GdnSlice] {
        &self.layers
    }

    /// The bytes one blob has to hold.
    pub fn convolution_len(&self) -> usize {
        self.convolution_len
    }

    /// The bytes the other blob has to hold.
    pub fn recurrent_len(&self) -> usize {
        self.recurrent_len
    }

    /// Check a stored snapshot against this codec without moving any bytes.
    ///
    /// This is the gate the restore runs before it writes: a blob that does not
    /// divide into this model's own shapes is refused here, so it can never
    /// leave the model with some layers written and others not.
    ///
    /// # Errors
    ///
    /// Refuses a blob of the wrong length, a wrong layer count, or a snapshot
    /// that names a different layout.
    pub fn check(
        &self,
        snapshot: &CacheGatedDelta,
        layout_identity: &str,
    ) -> Result<(), CodecError> {
        if layout_identity != self.layout_identity {
            return Err(CodecError::LayoutMismatch {
                wanted: self.layout_identity.clone(),
                found: layout_identity.to_string(),
            });
        }
        if snapshot.convolution.len() != self.convolution_len {
            return Err(CodecError::ConvolutionLength {
                wanted: self.convolution_len,
                found: snapshot.convolution.len(),
            });
        }
        if snapshot.recurrent.len() != self.recurrent_len {
            return Err(CodecError::RecurrentLength {
                wanted: self.recurrent_len,
                found: snapshot.recurrent.len(),
            });
        }
        Ok(())
    }

    /// Pack a model's two blobs into the pair the cache carries.
    ///
    /// The blobs are already laid out layer by layer by the model's own capture,
    /// so this checks the lengths and hands them over. It does not re-copy them,
    /// because a snapshot that had been through a second copy would be a second
    /// chance to disagree with the model.
    ///
    /// # Errors
    ///
    /// Refuses a capture whose lengths are not this layout's.
    pub fn encode(&self, state: &GatedDelta) -> Result<CacheGatedDelta, CodecError> {
        if state.convolution.len() != self.convolution_len {
            return Err(CodecError::ConvolutionLength {
                wanted: self.convolution_len,
                found: state.convolution.len(),
            });
        }
        if state.recurrent.len() != self.recurrent_len {
            return Err(CodecError::RecurrentLength {
                wanted: self.recurrent_len,
                found: state.recurrent.len(),
            });
        }
        CacheGatedDelta::new(state.convolution.clone(), state.recurrent.clone()).map_err(|_| {
            CodecError::ConvolutionLength {
                wanted: self.convolution_len,
                found: state.convolution.len(),
            }
        })
    }

    /// Pack an owned capture without cloning the recurrent or convolution blobs.
    pub fn encode_owned(&self, state: GatedDelta) -> Result<CacheGatedDelta, CodecError> {
        let conv_len = state.convolution.len();
        if conv_len != self.convolution_len {
            return Err(CodecError::ConvolutionLength {
                wanted: self.convolution_len,
                found: conv_len,
            });
        }
        if state.recurrent.len() != self.recurrent_len {
            return Err(CodecError::RecurrentLength {
                wanted: self.recurrent_len,
                found: state.recurrent.len(),
            });
        }
        CacheGatedDelta::new(state.convolution, state.recurrent).map_err(|_| {
            CodecError::ConvolutionLength {
                wanted: self.convolution_len,
                found: conv_len,
            }
        })
    }

    /// Unpack the cache's pair into the model's two blobs.
    ///
    /// # Errors
    ///
    /// Refuses a stored pair whose lengths are not this layout's.
    pub fn decode(&self, state: &CacheGatedDelta) -> Result<GatedDelta, CodecError> {
        self.check(state, &self.layout_identity)?;
        Ok(GatedDelta {
            convolution: state.convolution.clone(),
            recurrent: state.recurrent.clone(),
        })
    }
}

/// What one request's prefix reuse did, in the three numbers that matter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ReuseTelemetry {
    /// Tokens the cache already held for this prompt's prefix.
    pub matched: usize,
    /// The depth the gated-delta track was restored to.
    pub restored: usize,
    /// Tokens run to close the gap between the two tracks.
    pub replayed: usize,
    /// Whether anything was reused at all.
    pub hit: bool,
    /// Tokens stored by this request, if it reached a store depth.
    pub stored: usize,
}

/// A lease and the fence that covers the device work it protects.
///
/// The two are settled together because they are settled at the same instant:
/// the lease holds the segment against collection, and the fence holds the pages
/// against reuse until the write that reads them is finished. There is no state
/// in which one is released and the other is not.
pub struct RestoreGuard {
    lease: Option<PrefixLease>,
    fence: Option<Fence>,
    settled: bool,
}

impl RestoreGuard {
    /// Hold a lease and open the operation it covers.
    pub fn new(lease: PrefixLease, fence: Fence) -> Self {
        Self {
            lease: Some(lease),
            fence: Some(fence),
            settled: false,
        }
    }

    /// Whether the operation is finished and both holds are gone.
    pub fn is_settled(&self) -> bool {
        self.settled
    }

    /// Release the lease and complete the fence.
    ///
    /// The fence is completed **only** when the caller says the device work is
    /// finished. There is deliberately no `Drop` that completes it: a guard
    /// unwinding cannot know whether a command buffer is still in flight, and a
    /// fence completed early would let a collection reuse pages the device is
    /// still reading. An unsettled guard is a bug the type makes visible rather
    /// than one it papers over.
    pub fn settle(&mut self, cache: &mut PrefixCache) -> Result<(), PrefixCacheError> {
        if self.settled {
            return Ok(());
        }
        if let Some(lease) = self.lease.take() {
            cache.cache.release(lease)?;
        }
        if let Some(fence) = self.fence.take() {
            fence.complete();
        }
        self.settled = true;
        Ok(())
    }

    /// Release the lease and cancel the fence.
    ///
    /// Used when the operation failed. Cancelling says the pages were not read
    /// to completion, which is the honest state after a partial write, and it
    /// lets the cache reclaim them rather than waiting for a completion that is
    /// never coming.
    pub fn abort(&mut self, cache: &mut PrefixCache) -> Result<(), PrefixCacheError> {
        if self.settled {
            return Ok(());
        }
        if let Some(lease) = self.lease.take() {
            cache.cache.release(lease)?;
        }
        if let Some(fence) = self.fence.take() {
            fence.cancel();
        }
        self.settled = true;
        Ok(())
    }
}

/// The hot prefix cache, with its per-request namespace derivations, codec
/// and budget.
///
/// One instance belongs to one resident model. It is not `Send`: it holds the
/// tree, and the tree is not synchronized, so moving one between execution
/// threads is a decision the engine's threading model has to make rather than
/// something this type should allow by accident.
///
/// **Per-request namespaces (T15 R2).** The cache no longer stores a single
/// fixed namespace; the salt (and therefore the namespace identity) is
/// derived per request from `NamespaceFacts::namespace(layout, salt)`. A
/// text request supplies its caller salt; a visual request supplies a salt
/// that captures the visual request's identity through
/// `derive_visual_salt(admission, table, spans)` (T15 R2 W2) — the two
/// land in disjoint trees, so a visual request can never resurrect a
/// text-only prefix and vice versa. `match_prefix` / `store` / `begin` all
/// take `&Namespace` so the engine wrapper reads the right one for the
/// current call rather than reaching into a shared field.
pub struct PrefixCache {
    cache: CacheTree,
    facts: NamespaceFacts,
    layout: StateLayout,
    codec: GdnCodec,
    admission: Admission,
    session: SessionId,
    /// The session the tree's own pages are charged to, for the whole cache's life.
    ///
    /// A **separate** session on purpose. The pages the tree holds and the peak a
    /// request needs coexist, so the total has to see both; but they are not the
    /// same claim on the per-session cap, and charging them to one session made
    /// the cap stop meaning "one long-running instance" and start meaning
    /// "instance plus drafter". Splitting them is what lets the total bound
    /// `live + peak` while the session cap still bounds a single request.
    tree_session: SessionId,
    /// The ceiling on what the tree may hold, which is what the standing
    /// reservation was taken for.
    hot_bytes: u64,
    peak_reserved: u64,
    /// The cold tier behind this cache, when one is configured.
    cold: Option<ColdState>,
}

/// The cold tier's state inside the cache.
///
/// The tier answers on its own worker and is polled from the scheduler's tick,
/// so the answer to one adoption arrives some time after the question. The
/// question and the answer are therefore held here rather than returned.
struct ColdState {
    tier: ColdTier,
    /// The adoption this cache asked for and has not collected yet.
    outstanding: Option<u64>,
    /// The answer that arrived and has not been used.
    ready: Option<ColdRestore>,
}

impl PrefixCache {
    /// Build the cache and take its standing reservation for retained pages.
    ///
    /// # Errors
    ///
    /// Refuses an unusable configuration, and refuses to build at all when the
    /// gate cannot carry the pages the cache will hold. Failing here is better
    /// than building a cache whose first request is guaranteed to be refused.
    pub fn new(
        config: &PrefixCacheConfig,
        facts: &NamespaceFacts,
        text: &qwen3_5::TextConfig,
        context: usize,
    ) -> Result<Self, PrefixCacheError> {
        Self::new_with_cold(config, facts, text, context, None)
    }

    /// Build the cache with a cold tier behind it.
    ///
    /// The cold tier is the disk tier the cache's own prefixes outlive in. It
    /// is off unless a caller names one, and when it is on it carries the same
    /// page size and grid the tree does, because a payload written under one
    /// layout cannot be read back under another.
    ///
    /// # Errors
    ///
    /// Refuses an unusable configuration, and refuses to build at all when the
    /// gate cannot carry the pages the cache will hold. Failing here is better
    /// than building a cache whose first request is guaranteed to be refused.
    pub fn new_with_cold(
        config: &PrefixCacheConfig,
        facts: &NamespaceFacts,
        text: &qwen3_5::TextConfig,
        context: usize,
        cold: Option<&ColdCacheConfig>,
    ) -> Result<Self, PrefixCacheError> {
        Self::new_with_cold_and_format(config, facts, text, context, cold, KvFormat::Fp32)
    }

    /// Build the cache with a cold tier and an explicit KV storage precision.
    pub fn new_with_cold_and_format(
        config: &PrefixCacheConfig,
        facts: &NamespaceFacts,
        text: &qwen3_5::TextConfig,
        context: usize,
        cold: Option<&ColdCacheConfig>,
        kv_format: KvFormat,
    ) -> Result<Self, PrefixCacheError> {
        Self::new_with_cold_and_formats(
            config,
            facts,
            text,
            context,
            cold,
            kv_format,
            CachedStateFormat::Exact,
        )
    }

    /// Build the cache with a cold tier, explicit KV storage precision, and
    /// explicit cached GDN state format.
    pub fn new_with_cold_and_formats(
        config: &PrefixCacheConfig,
        facts: &NamespaceFacts,
        text: &qwen3_5::TextConfig,
        context: usize,
        cold: Option<&ColdCacheConfig>,
        kv_format: KvFormat,
        cached_state_format: CachedStateFormat,
    ) -> Result<Self, PrefixCacheError> {
        // The layout is cut for the cache's own page size and KV format, because
        // a page is what both the cache and the byte arithmetic count, and a
        // layout cut for a different one would describe bytes nobody stores.
        let layout = StateLayout::new_with_formats(
            text,
            context,
            config.page_size,
            kv_format,
            cached_state_format,
        )?;

        config.validate(&layout)?;
        let cache_config = config.cache_config()?;
        let cache = CacheTree::new(cache_config)?;
        let codec = GdnCodec::new(&layout);

        let mut admission =
            Admission::new(config.admission_total_bytes, config.admission_session_bytes)
                .map_err(PrefixCacheError::RetainedRefused)?;
        // One session for the whole instance, so the per-session cap bounds a
        // long-running instance rather than resetting every request.
        let session = SessionId(1);
        // **A second session, for the tree itself.**
        //
        // The retained pages and a request's transient peak exist at the same
        // time, so the total has to hold both. Before this charge existed,
        // nothing bounded that sum: the strongest static bound was
        // `live + peak <= hot_bytes + min(total, session)`, and the
        // configuration's own promise — that the total covers retained pages
        // *and* one request's transient bytes at the same time — was not true.
        //
        // Putting the standing charge in its own session is what makes it true
        // without changing a single public API in the cache crate: a session is
        // just a number, and `Admission::reserve` already checks the **total**
        // against every unfinished charge regardless of which session holds it.
        // So `hot_bytes + peak <= admission_total_bytes` now holds by construction,
        // while `peak <= admission_session_bytes` is checked against the instance
        // session alone and is unaffected by the tree.
        //
        // It used to be charged to the **request** session instead, where it
        // filled the cap completely and left nothing for the transient peak —
        // so a session cap set equal to the hot budget refused every request
        // this instance ever served.
        let tree_session = SessionId(0);
        // Held for the cache's life and deliberately not completed: `Admission`
        // owns the charge and is dropped with this struct, so the bytes go with
        // it and there is nothing to release by hand.
        admission
            .reserve(
                tree_session,
                PeakRequest {
                    // What the tree holds is key-value pages against a stored prefix,
                    // so that is the claim this is made under. The gate sums the
                    // fields, and only the sum reaches a limit.
                    kv: config.hot_bytes,
                    ..PeakRequest::default()
                },
            )
            .map_err(PrefixCacheError::RetainedRefused)?;

        // The cold tier, when one is named (either via the explicit `cold`
        // argument or via `config.cold_dir`). When opened from `config.cold_dir`,
        // scope the on-disk root to the deterministic `(model, weights, layout,
        // salt)` digest subdirectory so quota accounting, eviction, and startup
        // recovery only touch this model/layout's own cache entries.
        let derived_cold = match cold {
            Some(settings) => Some(settings.clone()),
            None => config.cold_dir.as_ref().map(|base_root| {
                let instance_ns = facts.namespace(&layout, &config.salt);
                let instance_id = cache::cold::NamespaceDigest::of(&instance_ns).as_hex();
                ColdCacheConfig {
                    root: base_root.join(instance_id),
                    disk_quota: config
                        .cold_disk_quota
                        .unwrap_or(PrefixCacheConfig::DEFAULT_COLD_DISK_QUOTA),
                }
            }),
        };
        let cold = match derived_cold.as_ref() {
            None => None,
            Some(settings) => Some(ColdState {
                tier: ColdTier::open(cold_config(settings, &cache_config)?)?,
                outstanding: None,
                ready: None,
            }),
        };

        Ok(Self {
            cache,
            facts: facts.clone(),
            codec,
            admission,
            session,
            tree_session,
            hot_bytes: config.hot_bytes,
            peak_reserved: config.hot_bytes,
            layout,
            cold,
        })
    }

    /// The facts this cache derives per-request namespaces from.
    ///
    /// The cache itself does not own a namespace; it owns the three
    /// identities (`model`, `weights`, `layout`) that any salt is folded
    /// through. A caller names the tree it wants by handing a salt to
    /// [`PrefixCache::derive_namespace`].
    pub fn facts(&self) -> &NamespaceFacts {
        &self.facts
    }

    /// Derive a per-request namespace from `salt`.
    ///
    /// The four identities (`model` + `weights` + `layout` + `salt`) name one
    /// tree; a different `salt` names a different tree. Two requests with
    /// the same `(model, weights, layout)` triple but different salts live
    /// in disjoint trees, so a request that does not pass a visual salt
    /// cannot resurrect a prefix another request built under a visual
    /// salt. The engine wrapper builds the salt once per call and threads
    /// the resulting namespace through `match_prefix` / `store` / `begin`
    /// so the tree lookup is keyed on it consistently.
    pub fn derive_namespace(&self, salt: &str) -> Namespace {
        self.facts.namespace(&self.layout, salt)
    }

    /// The cache's own configuration, including the checkpoint grid.
    pub fn config(&self) -> &CacheConfig {
        self.cache.config()
    }

    /// The layout this cache's pages were cut for.
    pub fn layout(&self) -> &StateLayout {
        &self.layout
    }

    /// The codec this cache's snapshots travel through.
    pub fn codec(&self) -> &GdnCodec {
        &self.codec
    }

    /// Bytes the tree holds right now.
    pub fn live_bytes(&self) -> u64 {
        self.cache.stats().live_bytes
    }

    /// Root directory of the active Cold Tier SSD store, or `None` when hot-only.
    pub fn cold_root(&self) -> Option<&std::path::Path> {
        self.cold.as_ref().and_then(|state| state.tier.root())
    }

    /// What the tree holds, and how it has been doing.
    pub fn stats(&self) -> Stats {
        self.cache.stats()
    }

    /// Run a collection pass and return what it reclaimed.
    ///
    /// # Errors
    ///
    /// Returns the cache's own error when a pass could not run.
    pub fn collect(&mut self, now_ms: u64) -> Result<GcReport, PrefixCacheError> {
        Ok(self.cache.gc(now_ms)?)
    }

    /// Proactively evict `fraction` (`0.0..=1.0`) of evictable (unpinned,
    /// unlocked) hot cache entries in LRU order.
    pub fn evict_fraction(&mut self, fraction: f32) -> Result<GcReport, PrefixCacheError> {
        Ok(self.cache.evict_fraction(fraction)?)
    }

    /// Read-only count of cached prefix tokens matching `tokens`, for
    /// cache-aware LPM scheduling without mutating the tree or stats.
    pub fn match_depth_hint(&self, namespace: &Namespace, tokens: &[u32]) -> usize {
        self.cache.match_depth_hint(namespace, tokens)
    }

    /// Read-only exact longest common token prefix length in the radix tree
    /// for `tokens` under `namespace`.
    pub fn lcp_tokens(&self, namespace: &Namespace, tokens: &[u32]) -> usize {
        self.cache.lcp_tokens(namespace, tokens)
    }

    /// Find the longest stored prefix of `tokens` under `namespace`.
    ///
    /// The namespace is the per-request salt the engine wrapper derived via
    /// [`PrefixCache::derive_namespace`]; a text request supplies its
    /// caller salt and a visual request supplies the salt that captures
    /// its visual identity (see T15 R2 W2). A match returns
    /// [`Restore::matched_tokens`] / [`Restore::snapshot_depth`] under
    /// exactly that namespace, so a tree that does not contain the
    /// namespace will not silently produce a hit through a different
    /// salt.
    pub fn match_prefix(&mut self, namespace: &Namespace, tokens: &[u32], now_ms: u64) -> Restore {
        self.cache.match_prefix(namespace, tokens, now_ms)
    }

    /// Hold `matched` against collection and open the operation it covers,
    /// asserting that the namespace the caller hands in agrees with the
    /// namespace the match was built under.
    ///
    /// `cache.lock` / `cache.begin_operation` already key the cache crate's
    /// own state on `matched.namespace()`; the engine wrapper accepts
    /// `namespace` as a parameter for symmetry with `match_prefix` and
    /// `store` and to surface a programming error early — a caller that
    /// hands a different one than the match was built under is a mistake,
    /// not a recoverable state, and `debug_assert!` is the cheapest way to
    /// catch it in tests without paying for it in release.
    pub fn begin(&mut self, namespace: &Namespace, matched: &Restore) -> RestoreGuard {
        debug_assert_eq!(
            namespace,
            matched.namespace(),
            "begin's namespace must agree with the matched prefix's namespace"
        );
        let lease = self.cache.lock(matched);
        let fence = self.cache.begin_operation(matched);
        RestoreGuard::new(lease, fence)
    }

    /// Restore both tracks of `matched` into `model` at `depth`.
    ///
    /// The caller runs the returned replay count itself, because replay is a
    /// decode loop and the caller owns the sampler's state. Both tracks are
    /// written before the model is allowed to run a token again.
    ///
    /// The writes are host synchronous over shared storage that the caller's last
    /// forward already finished with, so no encoder is involved. The caller
    /// owns the fence and completes it once this has returned, which is the
    /// only point at which the pages this read are known to be finished with.
    ///
    /// # Errors
    ///
    /// Refuses a snapshot the codec does not accept, and propagates any failure
    /// from a ranged transfer. Neither writes a byte before every length has
    /// been checked.
    pub fn restore(
        &self,
        model: &mut Model,
        matched: &Restore,
    ) -> Result<ReuseTelemetry, PrefixCacheError> {
        let Some(snapshot) = matched.snapshot() else {
            return Err(PrefixCacheError::Configuration {
                what: "restore",
                reason: "this match carries no gated-delta snapshot".to_string(),
            });
        };
        let depth = snapshot.depth();

        // Everything is checked before the first byte moves: the snapshot's
        // shapes, then every page's length. A payload that does not fit this
        // model is refused whole.
        self.codec
            .check(snapshot.state(), self.codec.layout_identity())?;
        let pages = &matched.pages()[..depth / self.layout.page_size()];
        let page_bytes = self.layout.page_bytes();
        for (index, page) in pages.iter().enumerate() {
            if page.bytes() != page_bytes {
                return Err(PrefixCacheError::State(qwen3_5::StateError::PageLength {
                    page_index: index,
                    wanted: page_bytes,
                    found: page.bytes(),
                }));
            }
        }

        prefix::restore_gated_delta_from_slices(
            model,
            &self.layout,
            &snapshot.state().convolution,
            &snapshot.state().recurrent,
        )?;
        // Fast zero-copy path: when every matched page is backed by a physical
        // slot in this model's own `KvPagePool`, attach the `Arc<PhysicalPage>`
        // handles directly into the request's GPU page table (0 KV bytes copied).
        // Pages promoted from the Cold Tier SSD or synthetic host payloads fall
        // back cleanly to a single copy into a newly allocated physical slot.
        let model_pool = Arc::clone(model.kv_pool());
        let all_zero_copy: Option<Vec<Arc<PhysicalPage>>> = pages
            .iter()
            .map(|page| {
                page.backing()
                    .and_then(|backing| backing.as_any().downcast_ref::<PhysicalPageBacking>())
                    .filter(|phys| phys.0.belongs_to(&model_pool))
                    .map(|phys| Arc::clone(&phys.0))
            })
            .collect();
        if let Some(physical_pages) = all_zero_copy {
            prefix::attach_physical_pages(model, &self.layout, &physical_pages)?;
        } else {
            for (index, page) in pages.iter().enumerate() {
                if let Some(phys) = page
                    .backing()
                    .and_then(|backing| backing.as_any().downcast_ref::<PhysicalPageBacking>())
                    .filter(|phys| phys.0.belongs_to(&model_pool))
                    .map(|phys| Arc::clone(&phys.0))
                {
                    model.set_kv_page(index, phys).map_err(|error| {
                        PrefixCacheError::State(qwen3_5::StateError::Device(error))
                    })?;
                } else {
                    prefix::restore_page(model, &self.layout, index, page.as_bytes())?;
                }
            }
        }
        // The restore moves the decode counter and the signed rotary offset
        // together, so neither domain can land without the other. A
        // text-only request restores offset `0`; a request with a visual
        // span sets its own offset afterwards.
        model
            .restore_position(depth, 0)
            .map_err(|error| PrefixCacheError::Configuration {
                what: "restore",
                reason: format!("the model could not take the restored position: {error}"),
            })?;

        // The pages beyond `depth` are not restored: the replay the caller is
        // about to run regenerates them from the very state just written. That
        // is why the gap has to be run rather than skipped.
        let replayed = matched.matched_tokens() - depth;

        Ok(ReuseTelemetry {
            matched: matched.matched_tokens(),
            restored: depth,
            replayed,
            hit: true,
            stored: 0,
        })
    }

    /// Capture one page out of the model's own state with zero KV byte copies.
    ///
    /// Clones the `Arc<PhysicalPage>` handle from the model's unified page pool
    /// and wraps it in a [`Page`] backed by [`PhysicalPageBacking`].
    ///
    /// # Errors
    ///
    /// Propagates a layout or range validation failure.
    pub fn capture_page(
        &self,
        model: &Model,
        page_index: usize,
    ) -> Result<PageRef, PrefixCacheError> {
        let physical = prefix::capture_physical_page(model, &self.layout, page_index)?;
        Ok(Page::from_backing(
            page_index as u64,
            Arc::new(PhysicalPageBacking(physical)),
        ))
    }

    /// Capture a complete gated-delta snapshot at the model's current position.
    ///
    /// The snapshot is labelled with `depth`, and the caller is asserting that
    /// the model's position is that depth. [`Model::position`] is the check: a
    /// capture taken deeper than its label would restore a recurrent state that
    /// is shallower than the pages beside it.
    ///
    /// # Errors
    ///
    /// Refuses a depth the model is not actually at, and propagates a transfer
    /// failure.
    pub fn capture_snapshot(
        &self,
        model: &Model,
        depth: usize,
    ) -> Result<Snapshot, PrefixCacheError> {
        if model.position() != depth {
            return Err(PrefixCacheError::Configuration {
                what: "snapshot",
                reason: format!(
                    "a snapshot labelled {depth} was taken with the model at {}",
                    model.position()
                ),
            });
        }
        let state = prefix::capture_gated_delta(model, &self.layout)?;
        self.pack_snapshot(depth, state)
    }

    /// Pack an already-captured `(convolution, recurrent)` payload into a complete
    /// [`Snapshot`] at `depth` without cloning the blobs.
    pub fn pack_snapshot(
        &self,
        depth: usize,
        state: GatedDelta,
    ) -> Result<Snapshot, PrefixCacheError> {
        let encoded =
            self.codec
                .encode_owned(state)
                .map_err(|_| PrefixCacheError::Configuration {
                    what: "snapshot",
                    reason: "the captured state does not match this layout's shapes".to_string(),
                })?;
        Ok(Snapshot::complete(depth, encoded))
    }

    /// Attach an intermediate checkpoint snapshot along an already-stored token
    /// run, charging only the snapshot bytes against `hot_bytes`.
    pub fn attach_checkpoint(
        &mut self,
        namespace: &Namespace,
        tokens: &[u32],
        snapshot: Snapshot,
        now_ms: u64,
    ) -> Result<bool, PrefixCacheError> {
        // Keep the parent run stamped before any budget-triggered GC pass so a
        // freshly inserted prefix (`last_access == 0` under Unix-epoch clocks)
        // is never evicted out from under its own intermediate checkpoints.
        self.cache.touch(namespace, tokens, now_ms);
        let incoming = snapshot.bytes();
        let live = self.cache.stats().live_bytes;
        if live.saturating_add(incoming) > self.hot_bytes {
            self.cache.gc_with_headroom(now_ms, incoming)?;
        }
        let live = self.cache.stats().live_bytes;
        if live.saturating_add(incoming) > self.hot_bytes {
            return Err(PrefixCacheError::OverBudget {
                live,
                incoming,
                budget: self.hot_bytes,
            });
        }
        let attached = self.cache.attach_checkpoint(namespace, tokens, snapshot)?;
        if attached {
            self.cache.touch(namespace, tokens, now_ms);
        }
        Ok(attached)
    }

    /// Store a captured prefix, or say the budget cannot hold it.
    ///
    /// The pages outlive this call, so the standing reservation is what covers
    /// them. A store that would push the tree past the budget that reservation
    /// covers is **refused**: adding it anyway would mean storing payload no
    /// reservation was ever taken for, and the standing charge would stop
    /// describing what is actually resident. One collection pass runs first,
    /// because a tree holding something stale may make room without the caller
    /// losing anything.
    ///
    /// # Errors
    ///
    /// Returns the cache's own error when the tokens and pages disagree or the
    /// snapshot is off the grid, and [`PrefixCacheError::OverBudget`] when the
    /// result would not fit.
    pub fn store(
        &mut self,
        namespace: &Namespace,
        tokens: &[u32],
        pages: &[PageRef],
        snapshot: Option<Snapshot>,
        now_ms: u64,
    ) -> Result<Inserted, PrefixCacheError> {
        let incoming: u64 = pages.iter().map(|page| page.bytes() as u64).sum::<u64>()
            + snapshot.as_ref().map_or(0, |state| state.bytes());

        let live = self.cache.stats().live_bytes;
        if live.saturating_add(incoming) > self.hot_bytes {
            // Make room the cheap way before refusing. The report is read but
            // not acted on here: a tree that could not meet its budget is a
            // cache miss, not a failed request, and the store is what decides.
            self.cache.gc_with_headroom(now_ms, incoming)?;
        }

        let live = self.cache.stats().live_bytes;
        if live.saturating_add(incoming) > self.hot_bytes {
            return Err(PrefixCacheError::OverBudget {
                live,
                incoming,
                budget: self.hot_bytes,
            });
        }

        let inserted = self.cache.insert(namespace, tokens, pages, snapshot)?;
        self.cache.touch(namespace, tokens, now_ms);
        Ok(inserted)
    }

    /// Whether what the tree holds is covered by the standing reservation.
    ///
    /// The reservation is what makes the cache's own budget true, so this is the
    /// fact a caller needs when it reasons about the gate's other charges.
    pub fn standing_covers_live(&self) -> bool {
        let stats = self.cache.stats();
        let bound = self.hot_bytes;
        stats.live_bytes <= bound && stats.retained_bytes <= bound
    }

    // -- the cold tier ------------------------------------------------------

    /// The scheduler's tick, for the cold tier.
    ///
    /// The tier answers on its own worker, so the answer to an adoption
    /// arrives some time after the question was asked. This is where the
    /// answer is collected. The tick performs no disk operation of its own, so
    /// polling it does not put a disk operation on the decode path.
    pub fn poll_cold(&mut self, now_ms: u64) {
        let Some(state) = self.cold.as_mut() else {
            return;
        };
        for event in state.tier.tick(now_ms) {
            let ColdEvent::Adopted {
                request, restore, ..
            } = event
            else {
                continue;
            };
            if state.outstanding == Some(request) {
                state.outstanding = None;
                state.ready = Some(*restore);
            }
        }
    }

    /// Ask the cold tier whether a deeper prefix survives on disk.
    ///
    /// The tier is asked only when nothing is already waiting for an answer,
    /// so one request cannot fill the queue with questions of its own.
    ///
    /// Returns whether a question is now outstanding.
    pub fn ask_cold(&mut self, namespace: &Namespace, tokens: &[u32], now_ms: u64) -> bool {
        let Some(state) = self.cold.as_mut() else {
            return false;
        };
        if state.outstanding.is_some() {
            return true;
        }
        match self
            .cache
            .adopt_cold(&mut state.tier, namespace, tokens, now_ms)
        {
            Ok(request) => {
                state.outstanding = Some(request);
                true
            }
            Err(error) => {
                eprintln!("genie: the cold tier refused this adoption: {error}");
                false
            }
        }
    }

    /// Promote an answer that has arrived into the tree.
    ///
    /// The answer belongs to this request only if it is under this namespace
    /// and is a prefix of these tokens. The tier checked the prefix when it
    /// answered; the prompt may have moved on since.
    ///
    /// The promoted pages become the tree's, so they are charged to the hot
    /// budget and the standing reservation covers them like any other page. A
    /// payload the tree cannot hold is a miss, not a failed request.
    ///
    /// Returns whether an answer was promoted.
    pub fn promote_cold(&mut self, namespace: &Namespace, tokens: &[u32], now_ms: u64) -> bool {
        let Some(ready) = self.cold.as_mut().and_then(|state| state.ready.take()) else {
            return false;
        };
        // A tier that found nothing answers with an empty restore. That is a
        // miss, and a miss is not something to put in the tree.
        if ready.depth() == 0 {
            return false;
        }
        if ready.namespace() != namespace || !tokens.starts_with(ready.tokens()) {
            // The answer is for another request. It is dropped rather than
            // held, and the next question asks again.
            return false;
        }
        let pages = ready.pages().to_vec();
        let snapshot = ready.snapshot().cloned();
        match self.store(namespace, ready.tokens(), &pages, snapshot, now_ms) {
            Ok(_) => true,
            Err(error) => {
                eprintln!("genie: the cold tier's answer did not fit the hot budget: {error}");
                false
            }
        }
    }

    /// The match this request restores from, with the cold tier consulted.
    ///
    /// The cold tier holds what the tree cannot. It is asked only when the
    /// tree cannot serve the prompt at all, because a tree that already holds
    /// the prefix has no use for a copy of it on disk. An answer that has
    /// arrived is promoted into the tree, so the match this returns is the
    /// tree's own match with the cold tier's pages in it.
    pub fn match_with_cold(
        &mut self,
        namespace: &Namespace,
        tokens: &[u32],
        now_ms: u64,
    ) -> Restore {
        // Collect whatever has arrived before the match is taken, so an answer
        // that is already waiting is promoted into this request's tree.
        self.poll_cold(now_ms);
        let found = self.match_prefix(namespace, tokens, now_ms);
        if found.matched_tokens() > 0 {
            return found;
        }
        // The tree has nothing for this prompt. Ask the cold tier whether
        // something deeper survives on disk, and promote an answer that has
        // already arrived.
        self.ask_cold(namespace, tokens, now_ms);
        self.promote_cold(namespace, tokens, now_ms);
        self.match_prefix(namespace, tokens, now_ms)
    }

    /// Offer a stored prefix to the cold tier.
    ///
    /// The cold tier holds what the tree cannot: a prefix that outlives the
    /// tree's budget, or the tree itself. Offering it is best-effort — the
    /// tier refuses what it cannot hold, and a refusal is a miss rather than a
    /// failed request.
    ///
    /// # Errors
    ///
    /// Propagates whatever the cold tier refused by.
    pub fn persist_to_cold(
        &mut self,
        namespace: &Namespace,
        tokens: &[u32],
        now_ms: u64,
    ) -> Result<(), ColdError> {
        let Some(state) = self.cold.as_mut() else {
            return Ok(());
        };
        // The tier's own binding wants the match, because the match is what
        // says which pages and which checkpoint the prefix is.
        let matched = self.cache.match_prefix(namespace, tokens, now_ms);
        if matched.matched_tokens() == 0 {
            return Ok(());
        }
        self.cache
            .persist_cold(&mut state.tier, &matched, tokens, now_ms)?;
        Ok(())
    }

    /// The bytes the cold tier holds on disk.
    ///
    /// These are **not** memory. The tier's own quota bounds them, and the
    /// gate below bounds what the tree holds in memory, so the two numbers are
    /// reported apart rather than added together.
    pub fn cold_disk_bytes(&self) -> u64 {
        self.cold
            .as_ref()
            .map_or(0, |state| state.tier.disk_bytes())
    }

    /// The bytes the cold tier has reserved for work that has not landed.
    ///
    /// Disk bytes the tier is holding a claim on, not memory the gate is
    /// holding. Reported apart for the same reason.
    pub fn cold_reserved_bytes(&self) -> u64 {
        self.cold
            .as_ref()
            .map_or(0, |state| state.tier.reserved_bytes())
    }

    /// Whether a cold tier is behind this cache.
    pub fn has_cold(&self) -> bool {
        self.cold.is_some()
    }

    /// What the cold tier has done.
    ///
    /// The tier's own counters are the proof that it was consulted: an
    /// adoption that answered is a question that was asked.
    pub fn cold_counters(&self) -> cache::cold::ColdCounters {
        self.cold
            .as_ref()
            .map_or_default(|state| state.tier.counters())
    }

    /// A clean exit for the cold tier.
    ///
    /// The tier leaves a trial marker when it opens, and the next start reads
    /// it: a start that finds the marker knows the previous start did not
    /// reach a clean exit, and it begins with an empty tree. Dropping this
    /// cache stops the tier's worker but leaves the marker, so a restart
    /// would find nothing. A clean exit is an explicit shutdown, and it is
    /// what makes the tier's records survive one.
    pub fn shutdown_cold(&mut self) {
        if let Some(state) = self.cold.take() {
            state.tier.shutdown();
        }
    }

    /// The ceiling on what the tree may hold.
    ///
    /// This is what the standing reservation was taken for, so it is the
    /// number the gate's committed bytes have to cover.
    pub fn hot_bytes(&self) -> u64 {
        self.hot_bytes
    }

    /// Reserve this request's transient peak, or say why not.
    ///
    /// The peak covers the bytes that exist at the busiest instant of a request
    /// that both restores and stores: the pages being read back, the codec's
    /// blobs, the snapshot the cache hands over, and the staging copy of one
    /// page. The retained pages the tree already holds are not in this number,
    /// because they are already covered by the standing reservation and counting
    /// them twice would make the gate refuse work it can actually afford.
    ///
    /// # Errors
    ///
    /// Returns the gate's own refusal, naming the demand and what is committed.
    pub fn reserve_peak(
        &mut self,
        matched: usize,
        store_depth: usize,
    ) -> Result<Reservation, PrefixCacheError> {
        let page_bytes = self.layout.page_bytes() as u64;
        let restore_pages = (matched / self.layout.page_size()) as u64;
        let store_pages = (store_depth / self.layout.page_size()) as u64;

        let peak = PeakRequest {
            // The pages read back out of the model into host memory.
            kv: page_bytes * restore_pages.max(store_pages),
            // The codec's two blobs plus the snapshot the cache hands over.
            gdn: (self.layout.snapshot_bytes() as u64) * 3,
            // One page staged for the write that puts it back.
            staging: page_bytes,
            // And that same page while the write is in flight.
            inflight: page_bytes,
            // The resident baseline, this request's scratch and the out-of-scope
            // tracks are all zero: they are the resident's own standing cost, and
            // counting them here would charge the same bytes once per request.
            ..PeakRequest::default()
        };

        let reservation = self
            .admission
            .reserve(self.session, peak)
            .map_err(PrefixCacheError::RetainedRefused)?;
        self.peak_reserved = reservation.bytes();
        Ok(reservation)
    }

    /// Give back a request's transient reservation.
    ///
    /// Only called once the request's own bytes are gone. A request that stored
    /// pages does not call this for them: those bytes are the tree's now, and the
    /// standing reservation is what covers them.
    pub fn release_peak(&mut self, reservation: &Reservation) {
        self.admission.complete(reservation);
    }

    /// Bytes the gate is holding right now, retained pages included.
    pub fn committed_bytes(&self) -> u64 {
        self.admission.committed()
    }

    /// Bytes this one session has committed right now.
    pub fn session_committed_bytes(&self) -> u64 {
        self.admission.session_committed(self.session)
    }

    /// Bytes the **tree's** session has committed right now.
    ///
    /// `hot_bytes` for the whole life of the cache. Read separately from
    /// [`Self::session_committed_bytes`] because that is the whole point of the
    /// two sessions: the pages and the peak are one claim on the total and two
    /// claims on nothing else.
    pub fn tree_session_committed_bytes(&self) -> u64 {
        self.admission.session_committed(self.tree_session)
    }

    /// The ceiling the tree's retained pages are held under.
    ///
    /// What covers them: the standing charge taken when the cache was built, in
    /// the tree's own session. `store` refuses `live + incoming > hot_bytes`, so
    /// what the tree holds never exceeds this, and `validate` has refused any
    /// `hot_bytes` that would leave no room above it for a request's peak.
    pub fn retained_ceiling(&self) -> u64 {
        self.hot_bytes
    }
}

/// A `PrefixCache` built from the standard test fixture, exposed at
/// module scope so `crates/engine/src/resident.rs`'s test module can
/// construct one without rebuilding the `qwen3_5::TextConfig` JSON
/// in two places. T15 R2C D3 — `visual_request_gets_visual_namespace_plan`
/// uses this to assert the (a)/(b) namespace-folding contract
/// (`caller_namespace != visual_namespace`, `text_namespace ==
/// caller_namespace`).
#[cfg(test)]
pub(super) fn cache_under_test_for_resident(hot_bytes: u64) -> PrefixCache {
    let facts = NamespaceFacts {
        model: "qwen3_5/4".to_string(),
        weights: "sha256-of-the-shard-bytes".to_string(),
    };
    let text: qwen3_5::TextConfig = {
        let document = r#"{
            "model_type": "qwen3_5_text",
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "full_attention_interval": 4,
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 16,
            "linear_num_value_heads": 4,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4,
            "attention_bias": false,
            "attn_output_gate": true,
            "hidden_act": "silu",
            "rms_norm_eps": 1e-6,
            "vocab_size": 512,
            "max_position_embeddings": 2048,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.5
            }
        }"#;
        serde_json::from_str(document).expect("the fixture configuration is valid")
    };
    let config = PrefixCacheConfig {
        page_size: 32,
        gdn_chunk: 1,
        hot_bytes,
        ttl_ms: 60_000,
        admission_total_bytes: hot_bytes * 2,
        admission_session_bytes: hot_bytes * 2,
        salt: "genie".to_string(),
        cold_dir: None,
        cold_disk_quota: None,
    };
    PrefixCache::new(&config, &facts, &text, 512).expect("the configuration is sound")
}

#[cfg(test)]
mod tests {
    use super::{
        store_bytes, CodecError, GdnCodec, NamespaceFacts, PrefixCache, PrefixCacheConfig,
        PrefixCacheError,
    };
    use crate::test_support::{
        cache_under_test, cache_with_cold, facts, fixture, layout, leave_a_prefix_on_disk, Root,
    };
    use cache::namespace::Namespace;
    use cache::page::{Page, PageRef};
    use cache::restore::GatedDelta as CacheGatedDelta;
    use qwen3_5::prefix::StateLayout;
    use std::time::Duration;

    /// Build a `Namespace` for one test call (T15 R2 W8). The cache
    /// wrapper used to hold a fixed namespace internally; the per-call
    /// `match_prefix` / `store` / `begin` signatures now require the
    /// caller to pass one. Tests that exercise those paths go through
    /// `cache.derive_namespace(salt)` for the cache's own facts, but
    /// engine-resident tests (the W6钉测 that build a `PrefixPlan`
    /// and call the cache with it) need a namespace whose identity
    /// matches the production code: the engine wrapper's caller salt
    /// for text requests and the visual salt from `derive_visual_salt`
    /// for visual requests. Both folds to one identity per call, so a
    /// helper that takes the two salts and produces one `Namespace`
    /// keeps the production shape without re-deriving the layout
    /// facts here.
    ///
    /// The helper is `pub(super)` so a `mod tests` inside `resident.rs`
    /// can call it too — the W6钉测
    /// (`visual_request_gets_visual_namespace_plan`) builds an
    /// admission, derives the visual salt, and threads the namespace
    /// through `PrefixCache::match_prefix` / `store`; the helper is
    /// the only ergonomic way to produce that namespace without a
    /// public `NamespaceFacts::new` import.
    #[allow(dead_code)] // engine-resident钉测 path uses it transitively; resident mod doesn't import.
    pub(super) fn mk_engine_namespace(
        cache: &PrefixCache,
        caller_salt: &str,
        visual_salt: Option<&str>,
    ) -> Namespace {
        let salt = visual_salt.unwrap_or(caller_salt);
        cache.derive_namespace(salt)
    }

    /// The codec's slices have to tile each blob exactly. A gap would leave part
    /// of a layer's state unwritten; an overlap would write one layer's state
    /// over another's, and both would still add up to the right total length.
    #[test]
    fn slices_tile_the_convolution_blob_with_no_gap_and_no_overlap() {
        let codec = GdnCodec::new(&layout(32));
        assert_eq!(codec.layer_count(), 3);

        let mut expected = 0usize;
        for slice in codec.slices() {
            assert_eq!(
                slice.convolution.start, expected,
                "layer {} starts wrong",
                slice.layer
            );
            assert_eq!(
                slice.convolution.end - slice.convolution.start,
                1536,
                "layer {} has the wrong convolution width",
                slice.layer
            );
            expected = slice.convolution.end;
        }
        assert_eq!(
            expected,
            codec.convolution_len(),
            "the slices must cover the whole blob"
        );
    }

    /// The same rule for the recurrent blob, which has a different per-layer
    /// width from the convolution one.
    #[test]
    fn slices_tile_the_recurrent_blob_with_no_gap_and_no_overlap() {
        let codec = GdnCodec::new(&layout(32));
        let mut expected = 0usize;
        for slice in codec.slices() {
            assert_eq!(
                slice.recurrent.start, expected,
                "layer {} starts wrong",
                slice.layer
            );
            assert_eq!(
                slice.recurrent.end - slice.recurrent.start,
                2048,
                "layer {} has the wrong recurrent width",
                slice.layer
            );
            expected = slice.recurrent.end;
        }
        assert_eq!(
            expected,
            codec.recurrent_len(),
            "the slices must cover the whole blob"
        );
    }

    /// Every layer writes into its own range, so the last layer's end is the
    /// blob's length and no layer's range reaches past it.
    #[test]
    fn no_slice_reaches_past_the_blob() {
        let codec = GdnCodec::new(&layout(32));
        for slice in codec.slices() {
            assert!(slice.convolution.end <= codec.convolution_len());
            assert!(slice.recurrent.end <= codec.recurrent_len());
        }
    }

    /// A snapshot that is one byte short in either blob is refused by name.
    /// This is the gate that runs before the model is written to, so a blob that
    /// does not divide into this model's shapes can never leave it half restored.
    #[test]
    fn refuses_a_blob_that_is_one_byte_short() {
        let codec = GdnCodec::new(&layout(32));
        let short_convolution = CacheGatedDelta::new(
            vec![0u8; codec.convolution_len() - 1],
            vec![0u8; codec.recurrent_len()],
        )
        .expect("a shorter blob is still a well-formed pair");
        assert_eq!(
            codec.check(&short_convolution, codec.layout_identity()),
            Err(CodecError::ConvolutionLength {
                wanted: codec.convolution_len(),
                found: codec.convolution_len() - 1,
            })
        );

        let short_recurrent = CacheGatedDelta::new(
            vec![0u8; codec.convolution_len()],
            vec![0u8; codec.recurrent_len() - 1],
        )
        .expect("a shorter blob is still a well-formed pair");
        assert_eq!(
            codec.check(&short_recurrent, codec.layout_identity()),
            Err(CodecError::RecurrentLength {
                wanted: codec.recurrent_len(),
                found: codec.recurrent_len() - 1,
            })
        );
    }

    /// A snapshot that carries only one of the two tensors cannot be built at
    /// all. The cache refuses it at construction, before the codec ever sees it,
    /// so the failure happens where the bytes are handed over rather than later
    /// where they would be written into a model.
    #[test]
    fn a_snapshot_missing_one_tensor_cannot_be_built() {
        let codec = GdnCodec::new(&layout(32));
        let no_recurrent = CacheGatedDelta::new(vec![0u8; codec.convolution_len()], Vec::new());
        assert!(
            no_recurrent.is_err(),
            "a snapshot without its recurrent state must not be constructible"
        );

        let no_convolution = CacheGatedDelta::new(Vec::new(), vec![0u8; codec.recurrent_len()]);
        assert!(
            no_convolution.is_err(),
            "a snapshot without its convolution state must not be constructible"
        );

        let both = CacheGatedDelta::new(
            vec![0u8; codec.convolution_len()],
            vec![0u8; codec.recurrent_len()],
        );
        assert!(both.is_ok(), "a snapshot with both halves is well formed");
    }

    /// A snapshot written for another layout is refused before its lengths are
    /// even considered. Two layouts can agree on a total length while disagreeing
    /// on the per-layer widths, so the layout has to be named.
    #[test]
    fn refuses_a_snapshot_written_for_another_layout() {
        let codec = GdnCodec::new(&layout(32));
        let matching = CacheGatedDelta::new(
            vec![0u8; codec.convolution_len()],
            vec![0u8; codec.recurrent_len()],
        )
        .expect("a well-formed pair");
        let error = codec
            .check(&matching, "genie.qwen3_5-layout/1 from elsewhere")
            .expect_err("a foreign layout must be refused");
        assert!(
            matches!(error, CodecError::LayoutMismatch { .. }),
            "got {error:?}"
        );
    }

    /// The same layout decodes to the same bytes it was handed, and the two
    /// halves stay separate. A codec that swapped them would still have the right
    /// total length and would be caught only by a wrong answer, not by a length.
    #[test]
    fn decoding_preserves_both_halves_under_their_own_lengths() {
        let codec = GdnCodec::new(&layout(32));
        let convolution: Vec<u8> = (0..codec.convolution_len())
            .map(|i| (i % 251) as u8)
            .collect();
        let recurrent: Vec<u8> = (0..codec.recurrent_len())
            .map(|i| ((i * 7) % 241) as u8)
            .collect();
        let stored = CacheGatedDelta::new(convolution.clone(), recurrent.clone())
            .expect("the pair is well formed");

        let decoded = codec.decode(&stored).expect("the lengths agree");
        assert_eq!(decoded.convolution, convolution);
        assert_eq!(decoded.recurrent, recurrent);
        assert_ne!(
            decoded.convolution, decoded.recurrent,
            "the two halves must not be the same buffer"
        );
    }

    /// Every byte a stored page costs is counted, so a budget smaller than one
    /// full prefix is refused before the cache is built rather than at the first
    /// request.
    #[test]
    fn refuses_a_hot_budget_below_one_stored_prefix() {
        let layout = layout(32);
        let needed = store_bytes(&layout);
        let config = PrefixCacheConfig {
            page_size: 32,
            gdn_chunk: 1,
            hot_bytes: needed - 1,
            ttl_ms: 1000,
            admission_total_bytes: needed * 2,
            admission_session_bytes: needed * 2,
            salt: "test".to_string(),
            cold_dir: None,
            cold_disk_quota: None,
        };
        assert!(
            config.validate(&layout).is_err(),
            "a budget that cannot hold one prefix must be refused"
        );
        assert!(config.validate(&layout.clone()).is_err());
    }

    /// The retained pages are charged once, and in a session of their own.
    ///
    /// Two figures, both load-bearing:
    ///
    /// - the **total** commitment is `hot_bytes`, so the tree's pages are a claim
    ///   the total budget actually holds, alongside a request's peak;
    /// - the **instance session** commitment is zero, so the pages do not eat the
    ///   cap the requests draw on. That second one is the defect fix11 left
    ///   behind in its other half: with both charges in one session, a cap set to
    ///   `hot_bytes` was full before the first request.
    #[test]
    fn the_retained_pages_are_charged_once_in_a_session_of_their_own() {
        let text = fixture();
        let context = 512;
        let layout = StateLayout::new(&text, context, 32).expect("the layout is legal");
        let hot_bytes = 1 << 20;
        let config = PrefixCacheConfig {
            page_size: 32,
            gdn_chunk: 1,
            hot_bytes,
            ttl_ms: 60_000,
            // Room above the ceiling for a request's peak, and a session cap
            // exactly equal to the ceiling: the shape that used to refuse
            // everything.
            admission_total_bytes: hot_bytes * 2,
            admission_session_bytes: hot_bytes,
            salt: "retained".to_string(),
            cold_dir: None,
            cold_disk_quota: None,
        };
        assert!(
            config.validate(&layout).is_ok(),
            "the validator accepts this configuration, so building it has to \
             work too"
        );
        let facts = NamespaceFacts {
            model: "qwen3_5/4".to_string(),
            weights: "sha256-of-the-shard-bytes".to_string(),
        };
        let cache = PrefixCache::new(&config, &facts, &text, context)
            .expect("the gate can carry the pages the tree may hold");

        // Charged once. The ceiling is what the charge is sized by, and it is in
        // the total — so a request's peak and the tree's pages now compete for
        // the same budget, which is what "the total covers retained pages and one
        // request's transient bytes" has always meant.
        assert_eq!(
            cache.retained_ceiling(),
            hot_bytes,
            "the retained pages are held under the tree's own ceiling"
        );
        assert_eq!(
            cache.committed_bytes(),
            hot_bytes,
            "the total budget is holding the pages, exactly once"
        );
        assert_eq!(
            cache.tree_session_committed_bytes(),
            hot_bytes,
            "and they are held in the tree's own session"
        );
        // The half that was the original defect: the session the requests are
        // charged to must still be empty at build time.
        assert_eq!(
            cache.session_committed_bytes(),
            0,
            "building must not spend the session the requests draw on"
        );
        assert!(
            cache.retained_ceiling() >= store_bytes(&layout),
            "that ceiling still covers what this layout's own pages cost"
        );
        assert!(
            cache.standing_covers_live(),
            "a fresh tree is empty, so what it holds is covered"
        );
    }

    /// The gate has to be able to carry the retained pages **and** a request.
    ///
    /// The retained pages stay charged for the whole life of the cache, and every
    /// request needs a transient peak on top of them, so a total that does not
    /// leave room above the hot budget would refuse every request this instance
    /// ever served. Equal is as broken as below: the standing charge would
    /// consume the whole total and leave a peak nothing could satisfy.
    #[test]
    fn refuses_a_gate_that_could_never_hold_the_retained_pages_and_a_request() {
        let layout = layout(32);
        let base = PrefixCacheConfig {
            page_size: 32,
            gdn_chunk: 1,
            hot_bytes: 1 << 20,
            ttl_ms: 1000,
            admission_total_bytes: 1 << 21,
            admission_session_bytes: 1 << 20,
            salt: "test".to_string(),
            cold_dir: None,
            cold_disk_quota: None,
        };
        assert!(
            base.validate(&layout).is_ok(),
            "the base configuration is sound"
        );

        // Below the retained pages, and exactly equal to them. Both leave no room
        // for a peak, and both are refused rather than accepted and then refused
        // once per request.
        for total in [(1 << 20) - 1, 1 << 20] {
            let starved = PrefixCacheConfig {
                admission_total_bytes: total,
                ..base.clone()
            };
            assert!(
                starved.validate(&layout).is_err(),
                "a total of {total} against {} bytes of retained pages must be refused",
                base.hot_bytes
            );
        }

        let starved_session = PrefixCacheConfig {
            admission_session_bytes: (1 << 20) - 1,
            ..base.clone()
        };
        assert!(
            starved_session.validate(&layout).is_err(),
            "a session cap below the retained pages must be refused"
        );
    }

    /// The gate refuses the peak that would push the tree and a request past the
    /// total together, and admits the one that fits.
    ///
    /// This is the claim the configuration's own documentation makes — the total
    /// covers retained pages **and** one request's transient bytes at the same
    /// time — and it was not true before the tree had a standing charge. The
    /// strongest bound the old shape could state was
    /// `live + peak <= hot_bytes + min(total, session)`, which lets the sum
    /// exceed the total by a whole ceiling.
    #[test]
    fn the_tree_and_a_request_are_bounded_by_the_same_total() {
        let text = fixture();
        let context = 512;
        let hot_bytes = 1 << 20;
        let facts = NamespaceFacts {
            model: "qwen3_5/4".to_string(),
            weights: "sha256-of-the-shard-bytes".to_string(),
        };
        // One ceiling above the total's floor, so a request that does not fit
        // alongside the tree cannot be blamed on a configuration nobody could
        // have used.
        let config = PrefixCacheConfig {
            page_size: 32,
            gdn_chunk: 1,
            hot_bytes,
            ttl_ms: 60_000,
            admission_total_bytes: hot_bytes * 2,
            admission_session_bytes: hot_bytes * 2,
            salt: "total".to_string(),
            cold_dir: None,
            cold_disk_quota: None,
        };
        let mut cache = PrefixCache::new(&config, &facts, &text, context)
            .expect("the ceiling leaves room above it for a peak");

        // The standing charge is the whole ceiling, so what is left under the
        // total is exactly the ceiling again.
        let room = cache.committed_bytes();
        assert_eq!(room, hot_bytes, "the tree holds the whole ceiling");
        let left = config.admission_total_bytes - room;
        assert_eq!(left, hot_bytes, "and leaves one ceiling for requests");

        // A request small enough to fit in what is left is admitted, and the
        // refusal that follows is the gate's own — not an arithmetic accident.
        let fits = cache
            .reserve_peak(32, 32)
            .expect("a small peak fits under the total");
        assert!(
            fits.bytes() <= left,
            "the admitted peak {} must fit the {left} bytes left",
            fits.bytes()
        );
        cache.release_peak(&fits);

        // Now the shape the counter-example used: a peak that would need more
        // than the total has left once the tree's pages are counted against it.
        // The gate must refuse it on the **total**, naming what is committed.
        let over = match cache.reserve_peak(context * 4, context * 4) {
            Ok(peak) => {
                cache.release_peak(&peak);
                panic!(
                    "a peak of {} was admitted with {} of {} already committed",
                    peak.bytes(),
                    room,
                    config.admission_total_bytes
                );
            }
            Err(error) => error,
        };
        let message = over.to_string();
        assert!(
            message.contains("admission_total_bytes")
                || message.contains("total budget")
                || message.contains("budget"),
            "the refusal must name the total budget it broke: {message}"
        );
    }

    /// A session cap equal to the hot ceiling must leave room for a request.
    ///
    /// This is the shape the device refused: the retained pages were charged as
    /// a standing reservation against the session, sized `hot_bytes`, so a
    /// session cap set to `hot_bytes` was full before the first request — and
    /// every request needs a transient peak. The reservation filled the cap the
    /// requests draw on, for bytes the same requests were about to pay for
    /// again as the pages they stored.
    #[test]
    fn a_session_cap_equal_to_the_hot_ceiling_still_admits_a_requests_peak() {
        let text = fixture();
        let context = 512;
        let hot_bytes = 1 << 20;
        let config = PrefixCacheConfig {
            page_size: 32,
            gdn_chunk: 1,
            hot_bytes,
            ttl_ms: 60_000,
            admission_total_bytes: hot_bytes * 2,
            admission_session_bytes: hot_bytes,
            salt: "session".to_string(),
            cold_dir: None,
            cold_disk_quota: None,
        };
        let facts = NamespaceFacts {
            model: "qwen3_5/4".to_string(),
            weights: "sha256-of-the-shard-bytes".to_string(),
        };
        let mut cache = PrefixCache::new(&config, &facts, &text, context)
            .expect("the tree's worst case fits the session cap, so it builds");

        assert_eq!(
            cache.session_committed_bytes(),
            0,
            "building must not spend the session the requests draw on"
        );

        let peak = cache.reserve_peak(64, 64).expect(
            "a request's transient peak is admitted: the retained pages \
                     were already bounded by the tree, so nothing else holds \
                     the session",
        );
        assert!(peak.bytes() > 0, "the peak it asked for is a real demand");
        cache.release_peak(&peak);
    }

    /// The three refusals a caller can hit by naming a number, checked so the
    /// configuration cannot be built into a cache that fails later.
    #[test]
    fn refuses_a_zero_page_size_zero_chunk_and_an_empty_salt() {
        let layout = layout(32);
        let base = PrefixCacheConfig {
            page_size: 32,
            gdn_chunk: 1,
            hot_bytes: 1 << 20,
            ttl_ms: 1000,
            admission_total_bytes: 1 << 21,
            admission_session_bytes: 1 << 21,
            salt: "genie".to_string(),
            cold_dir: None,
            cold_disk_quota: None,
        };
        assert!(base.validate(&layout).is_ok());

        for (field, broken) in [
            (
                "page size",
                PrefixCacheConfig {
                    page_size: 0,
                    ..base.clone()
                },
            ),
            (
                "gated-delta chunk",
                PrefixCacheConfig {
                    gdn_chunk: 0,
                    ..base.clone()
                },
            ),
            (
                "salt",
                PrefixCacheConfig {
                    salt: String::new(),
                    ..base.clone()
                },
            ),
        ] {
            assert!(
                broken.validate(&layout).is_err(),
                "a {field} this bad must be refused"
            );
        }
    }

    /// The ceiling on what the tree may hold, which is what the standing
    /// reservation was taken for.
    fn hot_budget(cache: &PrefixCache) -> u64 {
        cache.config().hot_bytes()
    }

    /// The retained pages are held under **one** stated bound, charged once.
    ///
    /// `store` refuses `live + incoming > hot_bytes`, so what the tree holds
    /// never exceeds its own ceiling — and the standing charge is sized by that
    /// same ceiling, so the gate is holding the worst case rather than the
    /// current one. A cache reports the same number twice only if something is
    /// charged for the pages twice, which is what used to fill the session cap
    /// and refuse every request that followed.
    #[test]
    fn the_retained_pages_are_held_under_one_stated_bound() {
        let cache = cache_under_test(512 * 1024 * 1024);
        assert!(
            cache.standing_covers_live(),
            "a fresh cache holds nothing and is covered"
        );
        let ceiling = hot_budget(&cache);
        assert_eq!(
            cache.retained_ceiling(),
            ceiling,
            "the bound the tree holds under is its own hot budget"
        );
        assert_eq!(
            cache.committed_bytes(),
            ceiling,
            "the gate is charged that ceiling once"
        );
        assert_eq!(
            cache.tree_session_committed_bytes(),
            ceiling,
            "in the tree's own session"
        );
        assert_eq!(
            cache.session_committed_bytes(),
            0,
            "and the session the requests draw on is still untouched"
        );
    }

    /// The gate has to keep paying for whatever the tree holds, including the
    /// payload an answer is still holding after a collection gave it up.
    ///
    /// The standing reservation is what makes the cache's own hot budget true,
    /// so the two have to agree: if the tree can hold more than the standing
    /// charge covers, the budget is a number nothing is paying for.
    #[test]
    fn the_standing_reservation_covers_what_the_tree_holds() {
        let cache = cache_under_test(512 * 1024 * 1024);
        assert!(
            cache.standing_covers_live(),
            "a fresh cache holds nothing and is covered"
        );
        // The reservation is the hot budget, and the tree's own budget is the
        // same number, so live bytes can never pass it.
        assert!(cache.committed_bytes() >= hot_budget(&cache));
    }

    /// A store the budget cannot carry is refused rather than kept.
    ///
    /// The alternative is the failure the coordinator named: the tree holds
    /// payload the standing reservation was never taken for, so the budget stops
    /// describing what is resident and the next request is promised memory that
    /// does not exist.
    #[test]
    fn a_store_the_budget_cannot_carry_is_refused() {
        // Above the floor `validate` enforces, so the cache builds, and below
        // what this deliberately oversized store needs.
        let mut cache = cache_under_test(512 * 1024);
        let layout_page = cache.layout().page_bytes() as u64;
        let pages_needed = 64u64;
        let incoming = layout_page * pages_needed;
        assert!(
            incoming > hot_budget(&cache),
            "the fixture has to be bigger than the budget for this to bite"
        );

        let tokens: Vec<u32> =
            (0..(cache.layout().page_size() * pages_needed as usize) as u32).collect();
        let pages: Vec<PageRef> = (0..pages_needed)
            .map(|index| Page::new(index, vec![0u8; layout_page as usize]))
            .collect();

        let refused = cache.store(
            &cache.derive_namespace("test"),
            &tokens,
            &pages,
            None,
            1_000,
        );
        assert!(
            matches!(refused, Err(PrefixCacheError::OverBudget { .. })),
            "a store past the budget must be refused, got {:?}",
            refused.err()
        );
        assert!(
            cache.standing_covers_live(),
            "and a refused store leaves nothing standing reservation does not cover"
        );
    }

    /// A store the budget can carry goes through and is then covered.
    #[test]
    fn a_store_the_budget_can_carry_is_kept_and_covered() {
        let mut cache = cache_under_test(512 * 1024);
        let page_bytes = cache.layout().page_bytes();
        let tokens: Vec<u32> = (0..cache.layout().page_size() as u32).collect();
        let pages = vec![Page::new(0, vec![0u8; page_bytes])];

        cache
            .store(
                &cache.derive_namespace("test"),
                &tokens,
                &pages,
                None,
                1_000,
            )
            .expect("a store the budget can carry");
        assert!(cache.standing_covers_live());
        assert!(
            cache.stats().live_bytes >= page_bytes as u64,
            "the pages are live once stored"
        );
    }

    /// This model's gated-delta state advances one token per forward, so the
    /// chunk that describes it is one token and the grid is the page size.
    /// Passing the page size as the chunk would describe a chunk the model does
    /// not have.
    #[test]
    fn a_one_token_chunk_gives_the_page_size_as_the_grid() {
        let config = PrefixCacheConfig {
            page_size: 32,
            gdn_chunk: 1,
            hot_bytes: 1 << 20,
            ttl_ms: 1000,
            admission_total_bytes: 1 << 21,
            admission_session_bytes: 1 << 21,
            salt: "genie".to_string(),
            cold_dir: None,
            cold_disk_quota: None,
        };
        let cache_config = config.cache_config().expect("the pair has a grid");
        assert_eq!(cache_config.page_size(), 32);
        assert_eq!(
            cache_config.grid(),
            32,
            "the grid is the page size for a one token chunk"
        );
    }

    /// The namespace carries all four components, and a change in any one of them
    /// separates the trees. A weights identity built from a path or a model name
    /// would collide here, which is the whole reason the weight component is a
    /// content digest.
    #[test]
    fn the_namespace_separates_on_any_of_its_four_components() {
        let base_layout = layout(32);
        let facts = NamespaceFacts {
            model: "qwen3_5/4".to_string(),
            weights: "sha256-of-the-shard-bytes".to_string(),
        };
        let base = facts.namespace(&base_layout, "genie");

        assert_ne!(
            NamespaceFacts {
                model: "qwen3_5/5".to_string(),
                ..facts.clone()
            }
            .namespace(&base_layout, "genie"),
            base,
            "a different model must not share a namespace"
        );
        assert_ne!(
            NamespaceFacts {
                weights: "sha256-of-other-bytes".to_string(),
                ..facts.clone()
            }
            .namespace(&base_layout, "genie"),
            base,
            "different weight bytes must not share a namespace"
        );
        assert_ne!(
            facts.namespace(&crate::prefix_cache::tests::layout(64), "genie"),
            base,
            "a different layout must not share a namespace"
        );
        assert_ne!(
            facts.namespace(&base_layout, "other-salt"),
            base,
            "a different salt must not share a namespace"
        );
        assert_eq!(
            facts.namespace(&base_layout, "genie"),
            base,
            "one set of facts has one namespace"
        );
    }

    // -- the cold tier ------------------------------------------------------

    /// The cold tier is consulted by the engine's restore path.
    ///
    /// A prefix that survives on disk is promoted into the tree, and the
    /// tree's own match then finds it. The engine never reads the disk
    /// itself: the tier answers on its worker and the answer arrives through
    /// the tick.
    #[test]
    fn a_cold_prefix_is_promoted_into_the_tree_and_then_matched() {
        let root = Root::new("promote");
        let layout = layout(32);
        let namespace = facts().namespace(&layout, "genie");
        let tokens: Vec<u32> = (0..64).collect();
        leave_a_prefix_on_disk(&root, &namespace, &tokens);

        let mut cache = cache_with_cold(&root, 512 * 1024);
        assert!(cache.has_cold(), "the cache has a cold tier behind it");
        assert_eq!(
            cache.match_prefix(&namespace, &tokens, 0).matched_tokens(),
            0,
            "the tree starts empty"
        );

        // The tree cannot serve the prompt, so the tier is asked. The answer
        // arrives on the tier's own worker, and the next call promotes it.
        let mut found = cache.match_with_cold(&namespace, &tokens, 0);
        for _ in 0..400 {
            if found.matched_tokens() > 0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
            found = cache.match_with_cold(&namespace, &tokens, 0);
        }
        assert_eq!(
            found.matched_tokens(),
            64,
            "the cold prefix was promoted into the tree and matched"
        );
        assert!(
            cache.stats().live_bytes > 0,
            "and the promoted pages are the tree's now"
        );
    }

    /// The cold tier's bytes are not the gate's bytes.
    ///
    /// The tier holds files on disk and the gate holds what the tree keeps in
    /// memory. A cold hit that is promoted moves bytes into the tree, and
    /// those bytes are charged to the hot budget like any other page — but the
    /// disk bytes are never charged to the gate, because they are not memory.
    #[test]
    fn the_cold_tiers_disk_bytes_are_not_the_gates_bytes() {
        let root = Root::new("accounting");
        let layout = layout(32);
        let namespace = facts().namespace(&layout, "genie");
        let tokens: Vec<u32> = (0..64).collect();
        leave_a_prefix_on_disk(&root, &namespace, &tokens);

        let hot_bytes = 512 * 1024;
        let mut cache = cache_with_cold(&root, hot_bytes);
        let before = cache.committed_bytes();
        assert_eq!(
            before, hot_bytes,
            "the gate holds the standing reservation for the tree's pages"
        );

        let mut found = cache.match_with_cold(&namespace, &tokens, 0);
        for _ in 0..400 {
            if found.matched_tokens() > 0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
            found = cache.match_with_cold(&namespace, &tokens, 0);
        }
        assert_eq!(found.matched_tokens(), 64, "the cold prefix was promoted");

        assert!(
            cache.cold_disk_bytes() > 0,
            "the tier holds its own files on disk"
        );
        assert_eq!(
            cache.committed_bytes(),
            before,
            "the disk bytes are not charged to the gate"
        );
        assert!(
            cache.standing_covers_live(),
            "and the standing reservation still covers what the tree holds"
        );
    }

    /// A cache with no cold tier is a cache with no cold tier.
    ///
    /// The tier is opt-in, and a caller that does not name one gets the
    /// behaviour the cache had before the tier existed.
    #[test]
    fn a_cache_without_a_cold_tier_has_none() {
        let cache = cache_under_test(512 * 1024);
        assert!(!cache.has_cold(), "no tier was named");
        assert_eq!(cache.cold_disk_bytes(), 0, "and it holds nothing");
        assert_eq!(cache.cold_reserved_bytes(), 0, "and reserves nothing");
    }

    #[test]
    fn cold_dir_scopes_root_and_quota_by_model_weights_layout_salt() {
        use metal::kv_pool::KvFormat;
        let base =
            std::env::temp_dir().join(format!("genie-cold-scoped-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let text = fixture();
        let make_cfg = |salt: &str| PrefixCacheConfig {
            page_size: 4,
            gdn_chunk: 1,
            hot_bytes: 512 * 1024,
            ttl_ms: 60_000,
            admission_total_bytes: 1024 * 1024,
            admission_session_bytes: 1024 * 1024,
            salt: salt.to_string(),
            cold_dir: Some(base.clone()),
            cold_disk_quota: Some(16 * 1024 * 1024),
        };
        let facts_a = NamespaceFacts {
            model: "qwen3_5/64/4".to_string(),
            weights: "weights-a".to_string(),
        };
        let facts_b = NamespaceFacts {
            model: "qwen3_5/64/4".to_string(),
            weights: "weights-b".to_string(),
        };

        let mut c1 = PrefixCache::new_with_cold_and_format(
            &make_cfg("genie"),
            &facts_a,
            &text,
            64,
            None,
            KvFormat::Bf16,
        )
        .expect("open c1");
        let r1 = c1.cold_root().expect("c1 cold root").to_path_buf();
        assert_eq!(r1.parent(), Some(base.as_path()));
        c1.shutdown_cold();

        // Reopening with identical (model, weights, layout, salt) resolves to the same root.
        let mut c1_reopen = PrefixCache::new_with_cold_and_format(
            &make_cfg("genie"),
            &facts_a,
            &text,
            64,
            None,
            KvFormat::Bf16,
        )
        .expect("reopen c1");
        assert_eq!(c1_reopen.cold_root(), Some(r1.as_path()));
        c1_reopen.shutdown_cold();

        // Changing weights, kv_format, or salt each yields a disjoint scoped subdirectory.
        let mut c_weights = PrefixCache::new_with_cold_and_format(
            &make_cfg("genie"),
            &facts_b,
            &text,
            64,
            None,
            KvFormat::Bf16,
        )
        .expect("open c_weights");
        let r_weights = c_weights.cold_root().expect("weights root").to_path_buf();
        c_weights.shutdown_cold();

        let mut c_kv = PrefixCache::new_with_cold_and_format(
            &make_cfg("genie"),
            &facts_a,
            &text,
            64,
            None,
            KvFormat::Int8,
        )
        .expect("open c_kv");
        let r_kv = c_kv.cold_root().expect("kv root").to_path_buf();
        c_kv.shutdown_cold();

        let mut c_salt = PrefixCache::new_with_cold_and_format(
            &make_cfg("other-salt"),
            &facts_a,
            &text,
            64,
            None,
            KvFormat::Bf16,
        )
        .expect("open c_salt");
        let r_salt = c_salt.cold_root().expect("salt root").to_path_buf();
        c_salt.shutdown_cold();

        assert_ne!(r1, r_weights);
        assert_ne!(r1, r_kv);
        assert_ne!(r1, r_salt);
        assert_ne!(r_weights, r_kv);
        assert_ne!(r_weights, r_salt);
        assert_ne!(r_kv, r_salt);

        let _ = std::fs::remove_dir_all(&base);
    }
}
