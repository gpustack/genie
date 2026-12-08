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
use cache::cold::{
    ColdConfig, ColdError, ColdEvent, ColdRestore, ColdTier, EvictionPolicy, NamespaceDigest,
};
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
use std::collections::{HashMap, HashSet};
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
    /// [`Self::DEFAULT_COLD_DISK_QUOTA`] (`8 GiB`) when [`Self::cold_dir`] is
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
/// Best-effort sidecar file written inside each scoped cold-tier root so
/// `genie cache ls` and `genie cache rm` can display human-readable model labels.
pub const COLD_SCOPE_METADATA_FILENAME: &str = "scope.json";

/// Best-effort atomic write of `scope.json` inside a scoped cold-tier root.
///
/// Failures are ignored so read-only or ephemeral directories never affect
/// cold-tier startup.
pub(crate) fn write_cold_scope_metadata(scoped_root: Option<&std::path::Path>, model: &str) {
    let Some(scoped_root) = scoped_root else {
        return;
    };
    let payload = serde_json::json!({ "model": model });
    let Ok(bytes) = serde_json::to_vec(&payload) else {
        return;
    };
    let path = scoped_root.join(COLD_SCOPE_METADATA_FILENAME);
    let tmp = scoped_root.join(format!(
        ".{COLD_SCOPE_METADATA_FILENAME}.tmp.{}",
        std::process::id()
    ));
    if std::fs::write(&tmp, bytes).is_ok() {
        let _ = std::fs::rename(&tmp, &path);
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColdCacheConfig {
    /// The directory the tier owns. The tier creates it if it is not there.
    pub root: PathBuf,
    /// The ceiling on what the tier's own files may hold.
    pub disk_quota: u64,
}

impl PrefixCacheConfig {
    /// Default Cold Tier SSD disk quota (`8 GiB`) when `cold_dir` is set
    /// without an explicit `cold_disk_quota`.
    pub const DEFAULT_COLD_DISK_QUOTA: u64 = 8 * 1024 * 1024 * 1024;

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

/// Polling interval while waiting for an outstanding Cold Tier adoption.
pub(crate) const COLD_ADOPT_POLL_INTERVAL: std::time::Duration =
    std::time::Duration::from_millis(1);

/// Maximum bounded wait when flushing pending Cold Tier writes on clean shutdown.
const COLD_SHUTDOWN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

/// Deterministic 64-bit token-sequence hash split into independent 32-bit halves.
fn deterministic_token_hash_pair(tokens: &[u32]) -> (u32, u32) {
    let mut lo = cache::cold::Crc32c::new();
    let mut hi = cache::cold::Crc32c::new();
    hi.update(&[0x5a, 0xa5, 0x3c, 0xc3]);
    for (idx, &tok) in tokens.iter().enumerate() {
        lo.update(&tok.to_le_bytes());
        let mixed = tok
            .wrapping_mul(0x9e37_79b9)
            .rotate_left(13)
            .wrapping_add(idx as u32);
        hi.update(&mixed.to_be_bytes());
    }
    (lo.finish(), hi.finish())
}

/// Full-prefix checkpoint fingerprint used to deduplicate in-flight and
/// persisted Cold Tier writes without suppressing sibling branches that share
/// the same bucket namespace and depth.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ColdCheckpointFingerprint {
    pub(crate) digest: cache::cold::NamespaceDigest,
    pub(crate) depth: usize,
    pub(crate) token_hash_lo: u32,
    pub(crate) token_hash_hi: u32,
}

impl ColdCheckpointFingerprint {
    pub(crate) fn of(namespace: &Namespace, tokens: &[u32]) -> Self {
        let (token_hash_lo, token_hash_hi) = deterministic_token_hash_pair(tokens);
        Self {
            digest: cache::cold::NamespaceDigest::of(namespace),
            depth: tokens.len(),
            token_hash_lo,
            token_hash_hi,
        }
    }
}

/// Wall-clock milliseconds since the Unix epoch for Cold Tier retention and
/// cache expiry timestamps.
pub(crate) fn cold_unix_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

/// Derive the per-prefix-bucket cold namespace over `tokens[..bucket_tokens.min(tokens.len())]`
/// so conversations that diverge inside the minimum restore depth (`2048` tokens)
/// never collide on `{depth}.pay` or contend in the same cold directory.
pub(crate) fn cold_record_namespace(
    namespace: &Namespace,
    tokens: &[u32],
    bucket_tokens: usize,
) -> Namespace {
    let bucket_len = bucket_tokens.min(tokens.len());
    let (lo, hi) = deterministic_token_hash_pair(&tokens[..bucket_len]);
    let salt = format!("{}:{lo:08x}{hi:08x}", namespace.salt());
    Namespace::new(namespace.model(), namespace.weights(), namespace.layout()).with_salt(salt)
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
        .queue_bytes(settings.disk_quota.max(cache::cold::DEFAULT_QUEUE_BYTES))
        .write_delay_ms(0)
        .page_size(cache.page_size())
        .grid(cache.grid())
        .file_prepare(metal::io::configure_cold_file_nocache)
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
    lease_id: u64,
    lease: Option<PrefixLease>,
    fence: Option<Fence>,
    settled: bool,
}

impl RestoreGuard {
    /// Hold a lease and open the operation it covers.
    pub fn new(lease: PrefixLease, fence: Fence) -> Self {
        Self {
            lease_id: lease.id(),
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
        cache.active_leases.remove(&self.lease_id);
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
        cache.active_leases.remove(&self.lease_id);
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

/// Matched prefix carrier from either the hot radix tree or a direct Cold Tier
/// SSD adoption when hot memory is pinned at capacity.
#[derive(Debug)]
pub enum PrefixMatch {
    /// Prefix matched in (or promoted into) the hot radix tree.
    Hot(Restore),
    /// Prefix adopted directly from the Cold Tier SSD without hot promotion
    /// because active retained pages temporarily filled `hot_bytes`.
    Cold(Box<ColdRestore>),
}

impl PrefixMatch {
    /// Page-aligned tokens matched by this carrier.
    pub fn matched_tokens(&self) -> usize {
        match self {
            Self::Hot(restore) => restore.matched_tokens(),
            Self::Cold(cold) => cold.depth(),
        }
    }

    /// Longest common token prefix length observed in the radix tree (or cold depth).
    pub fn lcp_tokens(&self) -> usize {
        match self {
            Self::Hot(restore) => restore.lcp_tokens(),
            Self::Cold(cold) => cold.depth(),
        }
    }

    /// Depth of the newest complete recurrent snapshot carried by this match.
    pub fn snapshot_depth(&self) -> Option<usize> {
        match self {
            Self::Hot(restore) => restore.snapshot_depth(),
            Self::Cold(cold) => cold.snapshot().map(Snapshot::depth),
        }
    }
}

/// Non-blocking outcome of consulting the hot radix tree and Cold Tier SSD.
#[derive(Debug)]
pub enum ColdMatchPoll {
    /// No deeper cold candidate exists (or cold adopt settled/timed out);
    /// caller may proceed immediately with this hot or direct-cold match.
    Ready(PrefixMatch),
    /// A deeper cold candidate exists on SSD and background I/O + CRC32C
    /// verification is still in flight. Callers on the scheduler thread must
    /// yield to active decode lanes and re-poll on subsequent ticks until
    /// [`Self::Ready`] rather than sleeping synchronously.
    Pending {
        /// Deadline by which the caller stops waiting and falls back to the
        /// hot radix match if SSD I/O stalls.
        deadline: std::time::Instant,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PrefixEntryKind {
    /// Reusable conversation resume point (`store` at full prompt boundary or
    /// promoted by a subsequent `match_prefix` hit).
    Ordinary,
    /// Disposable intermediate checkpoint (`store_checkpoint` or unpromoted
    /// mid-prefill boundary).
    Checkpoint,
}

#[derive(Debug, Clone)]
struct TrackedPrefixEntry {
    namespace: Namespace,
    tokens: Vec<u32>,
    kind: PrefixEntryKind,
    last_access_ms: u64,
    recency_seq: u64,
    intermediate_depths: Vec<usize>,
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
    tracked_entries: Vec<TrackedPrefixEntry>,
    next_recency_seq: u64,
    recent_matches: HashMap<(Namespace, usize), Vec<u32>>,
    active_leases: HashMap<u64, (Namespace, Vec<u32>)>,
    /// Maximum distinct conversation resume leaves protected from hot-budget GC
    /// and `MemoryGuard` `Warn` trimming (configured to `max_concurrency.max(2)`
    /// on multi-session residents; defaults to `1`).
    max_protected_branches: usize,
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
    /// Accepted cold-tier write requests still in flight, keyed by ticket.
    in_flight_writes: HashMap<u64, ColdCheckpointFingerprint>,
    /// Full-prefix fingerprints known to be persisted on disk.
    persisted: HashSet<ColdCheckpointFingerprint>,
    /// Highest scheduler clock observed by this cold tier, used on `Drop` flush.
    last_clock_ms: u64,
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
            Some(settings) => {
                let tier = ColdTier::open(cold_config(settings, &cache_config)?)?;
                write_cold_scope_metadata(tier.config().root(), &facts.model);
                Some(ColdState {
                    tier,
                    outstanding: None,
                    ready: None,
                    in_flight_writes: HashMap::new(),
                    persisted: HashSet::new(),
                    last_clock_ms: 0,
                })
            }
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
            tracked_entries: Vec::new(),
            next_recency_seq: 0,
            recent_matches: HashMap::new(),
            active_leases: HashMap::new(),
            max_protected_branches: 1,
        })
    }

    /// Configure the maximum number of distinct conversation resume leaves
    /// protected from hot-budget GC and `MemoryGuard` `Warn` trimming.
    pub fn with_max_protected_branches(mut self, max_protected_branches: usize) -> Self {
        self.max_protected_branches = max_protected_branches.max(1);
        self
    }

    /// Update the maximum number of distinct conversation resume leaves
    /// protected from hot-budget GC and `MemoryGuard` `Warn` trimming.
    pub fn set_max_protected_branches(&mut self, max_protected_branches: usize) {
        self.max_protected_branches = max_protected_branches.max(1);
    }

    /// Current maximum number of distinct conversation resume leaves protected
    /// during hot-budget GC and `MemoryGuard` `Warn` trimming.
    pub const fn max_protected_branches(&self) -> usize {
        self.max_protected_branches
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

    /// Bytes in the hot tree that have no external strong reference and can be
    /// reclaimed immediately by eviction.
    pub fn freeable_live_bytes(&self) -> u64 {
        let stats = self.cache.stats();
        stats.live_bytes.saturating_sub(stats.retained_bytes)
    }

    /// Root directory of the active Cold Tier SSD store, or `None` when hot-only.
    pub fn cold_root(&self) -> Option<&std::path::Path> {
        self.cold.as_ref().and_then(|state| state.tier.root())
    }

    /// What the tree holds, and how it has been doing.
    pub fn stats(&self) -> Stats {
        self.cache.stats()
    }

    fn drain_cold_events(&mut self) {
        if let Some(clock_ms) = self.cold.as_ref().map(|state| state.last_clock_ms) {
            self.poll_cold(clock_ms);
        }
    }

    /// Run a collection pass and return what it reclaimed.
    pub fn collect(&mut self, now_ms: u64) -> Result<GcReport, PrefixCacheError> {
        self.drain_cold_events();
        let report = self.cache.gc(now_ms)?;
        self.prune_dead_tracked_entries();
        Ok(report)
    }

    /// Proactively evict `fraction` (`0.0..=1.0`) of evictable (unpinned,
    /// unlocked) hot cache entries in LRU order.
    pub fn evict_fraction(&mut self, fraction: f32) -> Result<GcReport, PrefixCacheError> {
        self.drain_cold_events();
        let report = self.cache.evict_fraction(fraction)?;
        if fraction > 0.0 {
            self.prune_dead_tracked_entries();
        }
        Ok(report)
    }

    fn next_seq(&mut self) -> u64 {
        self.next_recency_seq = self.next_recency_seq.saturating_add(1);
        self.next_recency_seq
    }

    fn prune_dead_tracked_entries(&mut self) {
        let cache = &self.cache;
        self.tracked_entries.retain_mut(|entry| {
            if entry.tokens.is_empty()
                || cache.match_depth_hint(&entry.namespace, &entry.tokens) < entry.tokens.len()
            {
                return false;
            }
            entry
                .intermediate_depths
                .retain(|&d| d < entry.tokens.len());
            true
        });
    }

    fn record_stored_entry(
        &mut self,
        namespace: &Namespace,
        stored_tokens: &[u32],
        now_ms: u64,
        kind: PrefixEntryKind,
    ) {
        if stored_tokens.is_empty() {
            return;
        }
        self.prune_dead_tracked_entries();
        let seq = self.next_seq();
        if let Some(existing) = self
            .tracked_entries
            .iter_mut()
            .find(|entry| entry.namespace == *namespace && entry.tokens.as_slice() == stored_tokens)
        {
            existing.last_access_ms = now_ms;
            existing.recency_seq = seq;
            if kind == PrefixEntryKind::Ordinary {
                existing.kind = PrefixEntryKind::Ordinary;
            }
            return;
        }
        let mut inherited_depths: Vec<usize> = Vec::new();
        for anc in &self.tracked_entries {
            if anc.namespace == *namespace
                && anc.tokens.len() < stored_tokens.len()
                && stored_tokens.starts_with(&anc.tokens)
            {
                inherited_depths.extend_from_slice(&anc.intermediate_depths);
                if anc.kind == PrefixEntryKind::Checkpoint {
                    inherited_depths.push(anc.tokens.len());
                }
            }
        }
        inherited_depths.sort_unstable();
        inherited_depths.dedup();
        inherited_depths.retain(|&d| d > 0 && d < stored_tokens.len());
        self.tracked_entries.push(TrackedPrefixEntry {
            namespace: namespace.clone(),
            tokens: stored_tokens.to_vec(),
            kind,
            last_access_ms: now_ms,
            recency_seq: seq,
            intermediate_depths: inherited_depths,
        });
    }

    fn is_entry_leased(&self, idx: usize) -> bool {
        let entry = &self.tracked_entries[idx];
        self.active_leases.values().any(|(ns, toks)| {
            ns == &entry.namespace
                && toks.len() >= entry.tokens.len()
                && toks.starts_with(&entry.tokens)
        })
    }

    fn live_leaf_indices(&self) -> Vec<usize> {
        let mut leaves = Vec::new();
        for (i, entry) in self.tracked_entries.iter().enumerate() {
            let has_descendant = self.tracked_entries.iter().enumerate().any(|(j, other)| {
                i != j
                    && other.namespace == entry.namespace
                    && other.tokens.len() > entry.tokens.len()
                    && other.tokens.starts_with(&entry.tokens)
            });
            if !has_descendant {
                leaves.push(i);
            }
        }
        leaves
    }

    /// Whether two tracked entries belong to the same conversation lineage
    /// (same namespace, sharing at least 75% of the shorter entry's token
    /// prefix, AND diverging by at most `MAX_SIBLING_TAIL_DIVERGENCE_TOKENS`
    /// tokens so multi-turn trailing assistant suffix edits coalesce while
    /// distinct concurrent sessions branching from a large shared repository
    /// prefix keep independent resume-point protection).
    fn same_conversation_branch(&self, a: usize, b: usize) -> bool {
        const MAX_SIBLING_TAIL_DIVERGENCE_TOKENS: usize = 2048;

        let ea = &self.tracked_entries[a];
        let eb = &self.tracked_entries[b];
        if ea.namespace != eb.namespace {
            return false;
        }
        let page_size = self.cache.config().page_size().max(1);
        let min_len = ea.tokens.len().min(eb.tokens.len());
        if min_len < page_size {
            return false;
        }
        let common = ea
            .tokens
            .iter()
            .zip(eb.tokens.iter())
            .take_while(|(x, y)| x == y)
            .count();
        common.saturating_mul(4) >= min_len.saturating_mul(3)
            && min_len.saturating_sub(common) <= MAX_SIBLING_TAIL_DIVERGENCE_TOKENS
    }

    /// Whether `victim` is a superseded sibling tail of a conversation that
    /// already has a newer or deeper live entry in RAM sharing at least 75% of
    /// its prefix.
    fn is_superseded_sibling_leaf(&self, victim: usize) -> bool {
        let Some(v) = self.tracked_entries.get(victim) else {
            return false;
        };
        self.tracked_entries.iter().enumerate().any(|(j, other)| {
            j != victim
                && self.same_conversation_branch(victim, j)
                && (other.recency_seq > v.recency_seq || other.tokens.len() > v.tokens.len())
        })
    }

    /// Select up to `max_protected` distinct unleased live leaf resume points,
    /// prioritizing one newest `Ordinary` leaf per distinct conversation first
    /// so divergent turn tails of one active session never crowd out concurrent
    /// sessions, then filling remaining slots with secondary `Ordinary` or
    /// `Checkpoint` leaves.
    fn select_resume_point_indices(&self, leaves: &[usize], max_protected: usize) -> Vec<usize> {
        let limit = max_protected.max(1);
        let mut ordinary: Vec<usize> = leaves
            .iter()
            .copied()
            .filter(|&i| {
                !self.is_entry_leased(i)
                    && self.tracked_entries[i].kind == PrefixEntryKind::Ordinary
            })
            .collect();
        ordinary.sort_by(|&a, &b| {
            let ea = &self.tracked_entries[a];
            let eb = &self.tracked_entries[b];
            (eb.recency_seq, eb.tokens.len()).cmp(&(ea.recency_seq, ea.tokens.len()))
        });
        let mut selected = Vec::with_capacity(limit);
        let mut secondary = Vec::new();
        for idx in ordinary {
            if selected.len() >= limit {
                break;
            }
            if selected
                .iter()
                .any(|&s| self.same_conversation_branch(idx, s))
            {
                secondary.push(idx);
            } else {
                selected.push(idx);
            }
        }
        for idx in secondary {
            if selected.len() >= limit {
                break;
            }
            selected.push(idx);
        }
        if selected.len() >= limit {
            return selected;
        }
        let mut checkpoints: Vec<usize> = leaves
            .iter()
            .copied()
            .filter(|&i| {
                !self.is_entry_leased(i)
                    && self.tracked_entries[i].kind != PrefixEntryKind::Ordinary
            })
            .collect();
        checkpoints.sort_by(|&a, &b| {
            let ea = &self.tracked_entries[a];
            let eb = &self.tracked_entries[b];
            (eb.recency_seq, eb.tokens.len()).cmp(&(ea.recency_seq, ea.tokens.len()))
        });
        let need = limit.saturating_sub(selected.len());
        selected.extend(checkpoints.into_iter().take(need));
        selected
    }

    /// Newest unpinned leaf resume point protected during `Warn` shedding.
    pub fn resume_point(&self) -> Option<(&Namespace, &[u32])> {
        let leaves = self.live_leaf_indices();
        let idx = self
            .select_resume_point_indices(&leaves, self.max_protected_branches)
            .first()
            .copied()?;
        let entry = &self.tracked_entries[idx];
        Some((&entry.namespace, entry.tokens.as_slice()))
    }

    /// All unpinned conversation resume points currently protected during
    /// hot-budget GC and `Warn` shedding (up to [`Self::max_protected_branches`]).
    pub fn resume_points(&self) -> Vec<(&Namespace, &[u32])> {
        let leaves = self.live_leaf_indices();
        self.select_resume_point_indices(&leaves, self.max_protected_branches)
            .into_iter()
            .map(|idx| {
                let entry = &self.tracked_entries[idx];
                (&entry.namespace, entry.tokens.as_slice())
            })
            .collect()
    }

    /// Persist an unbacked `Ordinary` leaf to `ColdTier` with `hot_resident = false`
    /// before removing it from hot RAM so concurrent multi-turn sessions can
    /// restore from SSD instead of suffering full re-prefill.
    fn spill_victim_to_cold_before_evict(&mut self, victim: usize, now_ms: u64) {
        const DETACH_HOST_COPY_MAX_BYTES: u64 = 64 * 1024 * 1024;

        if self.cold.is_none() {
            return;
        }
        let Some(entry) = self.tracked_entries.get(victim) else {
            return;
        };
        if entry.kind != PrefixEntryKind::Ordinary || self.is_superseded_sibling_leaf(victim) {
            return;
        }
        let ns = entry.namespace.clone();
        let tokens = entry.tokens.clone();
        let access_ms = entry.last_access_ms;
        if tokens.len() < cache::cold::MIN_RESTORE_TOKENS {
            return;
        }
        let cold_ns = cold_record_namespace(&ns, &tokens, cache::cold::MIN_RESTORE_TOKENS);
        let fingerprint = ColdCheckpointFingerprint::of(&cold_ns, &tokens);
        if let Some(state) = self.cold.as_mut() {
            if state
                .in_flight_writes
                .values()
                .any(|in_flight| *in_flight == fingerprint)
            {
                return;
            }
            if state.persisted.contains(&fingerprint) {
                if state.tier.contains_record(&cold_ns, tokens.len()) {
                    return;
                }
                state.persisted.remove(&fingerprint);
            }
            if state.tier.has_record_at_or_deeper(&cold_ns, tokens.len()) {
                return;
            }
        }
        let matched = self.cache.match_prefix(&ns, &tokens, access_ms);
        let depth = matched.matched_tokens();
        if depth < tokens.len() || depth < cache::cold::MIN_RESTORE_TOKENS {
            return;
        }
        let raw_pages = matched.pages();
        let all_host_pages = raw_pages.iter().all(|p| p.slot_id().is_none());
        let total_page_bytes: u64 = raw_pages.iter().map(|p| p.bytes() as u64).sum();
        let (pages, snapshot) = if all_host_pages && total_page_bytes <= DETACH_HOST_COPY_MAX_BYTES
        {
            // Detach small host-backed pages/snapshots from the radix tree's weak
            // registry so hot eviction immediately frees `live_bytes` while ColdTier
            // writes asynchronously.
            let detached_pages: Vec<PageRef> = raw_pages
                .iter()
                .map(|p| Page::new(p.id().index(), p.as_bytes().to_vec()))
                .collect();
            let detached_snap = matched.snapshot().map(|s| {
                let gdn = s.state();
                Snapshot::complete(
                    s.depth(),
                    CacheGatedDelta {
                        convolution: gdn.convolution.clone(),
                        recurrent: gdn.recurrent.clone(),
                    },
                )
            });
            (detached_pages, detached_snap)
        } else {
            (raw_pages.to_vec(), matched.snapshot().cloned())
        };
        drop(matched);
        let clock_ms = self
            .cold
            .as_ref()
            .map_or(now_ms, |s| s.last_clock_ms.max(now_ms))
            .max(access_ms);
        let _ = self.submit_restore_point_to_cold(
            &ns,
            &tokens[..depth],
            &pages,
            snapshot,
            false,
            clock_ms,
        );
    }

    fn lock_entries_temporarily(&mut self, indices: &[usize]) -> Vec<PrefixLease> {
        let mut leases = Vec::with_capacity(indices.len());
        for &idx in indices {
            if let Some(entry) = self.tracked_entries.get(idx) {
                let matched =
                    self.cache
                        .match_prefix(&entry.namespace, &entry.tokens, entry.last_access_ms);
                if matched.matched_tokens() > 0 {
                    leases.push(self.cache.lock(&matched));
                }
            }
        }
        leases
    }

    fn release_temporary_leases(&mut self, leases: Vec<PrefixLease>) {
        for lease in leases {
            let _ = self.cache.release(lease);
        }
    }

    fn max_shared_depth_with_other_tracked(&self, target_idx: usize) -> usize {
        let page_size = self.cache.config().page_size().max(1);
        let target = &self.tracked_entries[target_idx];
        let mut max_shared = 0usize;
        for (j, other) in self.tracked_entries.iter().enumerate() {
            if j == target_idx || other.namespace != target.namespace {
                continue;
            }
            let common = target
                .tokens
                .iter()
                .zip(other.tokens.iter())
                .take_while(|(a, b)| a == b)
                .count();
            let aligned = (common / page_size) * page_size;
            max_shared = max_shared.max(aligned);
        }
        max_shared
    }

    fn estimated_exclusive_entry_bytes(&mut self, target_idx: usize) -> u64 {
        let page_size = self.cache.config().page_size().max(1);
        let shared_depth = self.max_shared_depth_with_other_tracked(target_idx);
        let shared_pages = shared_depth / page_size;
        let ns = self.tracked_entries[target_idx].namespace.clone();
        let tokens = self.tracked_entries[target_idx].tokens.clone();
        let access_ms = self.tracked_entries[target_idx].last_access_ms;
        let intermediate = self.tracked_entries[target_idx].intermediate_depths.clone();
        let matched = self.cache.match_prefix(&ns, &tokens, access_ms);
        let mut bytes: u64 = matched
            .pages()
            .iter()
            .skip(shared_pages)
            .map(|p| p.bytes() as u64)
            .sum();
        if let Some(snap) = matched.snapshot().filter(|s| s.depth() > shared_depth) {
            bytes = bytes.saturating_add(snap.bytes());
        }
        drop(matched);
        for d in intermediate {
            if d > shared_depth && d < tokens.len() {
                let sub = self.cache.match_prefix(&ns, &tokens[..d], access_ms);
                if let Some(snap) = sub.snapshot().filter(|s| s.depth() == d) {
                    bytes = bytes.saturating_add(snap.bytes());
                }
            }
        }
        bytes
    }

    fn entry_has_freeable_payload(&mut self, idx: usize) -> bool {
        let baseline = self.cache.stats().retained_bytes;
        if baseline == 0 {
            return true;
        }
        let ns = self.tracked_entries[idx].namespace.clone();
        let tokens = self.tracked_entries[idx].tokens.clone();
        let access_ms = self.tracked_entries[idx].last_access_ms;
        let probe = self.cache.match_prefix(&ns, &tokens, access_ms);
        let after = self.cache.stats().retained_bytes;
        drop(probe);
        after > baseline
    }

    /// Incrementally shed up to `target_bytes` (strictly capped by `max_bytes`)
    /// under `MemoryPressureLevel::Warn`:
    /// 1. Evict disposable intermediate checkpoints (`store_checkpoint` leaves
    ///    and intermediate `attach_checkpoint` snapshots) first,
    /// 2. Evict oldest unlocked ordinary states next,
    /// 3. Always preserve the newest unpinned conversation resume point
    ///    (`keepResumePoint`).
    pub fn evict_warn_bytes(
        &mut self,
        target_bytes: u64,
        max_bytes: u64,
    ) -> Result<GcReport, PrefixCacheError> {
        self.drain_cold_events();
        let initial = self.cache.evict_fraction(0.0)?;
        self.prune_dead_tracked_entries();
        let cap_bytes = target_bytes.min(max_bytes);
        if cap_bytes == 0 {
            return Ok(GcReport {
                live_bytes: self.cache.stats().live_bytes,
                ..initial
            });
        }

        let mut total_evicted = 0usize;
        let mut total_evicted_bytes = 0u64;
        let mut total_freed_bytes = initial.freed_bytes;
        let mut total_retained_bytes = 0u64;
        let mut total_skipped = 0usize;
        let mut shed_bytes = 0u64;

        // Pass 1a: Evict standalone disposable `Checkpoint` leaves (excluding protected resume points).
        loop {
            if shed_bytes >= cap_bytes {
                break;
            }
            self.prune_dead_tracked_entries();
            let leaves = self.live_leaf_indices();
            let protected = self.select_resume_point_indices(&leaves, self.max_protected_branches);
            let mut candidates: Vec<usize> = leaves
                .iter()
                .copied()
                .filter(|&i| {
                    !protected.contains(&i)
                        && !self.is_entry_leased(i)
                        && self.tracked_entries[i].kind == PrefixEntryKind::Checkpoint
                })
                .collect();
            candidates.sort_by_key(|&i| {
                let e = &self.tracked_entries[i];
                (e.last_access_ms, e.recency_seq)
            });
            let mut chosen = None;
            for cand in candidates {
                if self.entry_has_freeable_payload(cand) {
                    chosen = Some(cand);
                    break;
                }
            }
            let Some(victim) = chosen else {
                break;
            };
            let est_bytes = self.estimated_exclusive_entry_bytes(victim);
            if est_bytes > max_bytes.saturating_sub(shed_bytes) {
                break;
            }
            if shed_bytes > 0 && shed_bytes.saturating_add(est_bytes) > cap_bytes {
                break;
            }
            let lock_indices: Vec<usize> = (0..self.tracked_entries.len())
                .filter(|&j| j != victim)
                .collect();
            let leases = self.lock_entries_temporarily(&lock_indices);
            let rep = self.cache.evict_fraction(1.0)?;
            self.release_temporary_leases(leases);
            if rep.evicted == 0 {
                break;
            }
            shed_bytes = shed_bytes.saturating_add(rep.evicted_bytes);
            total_evicted += rep.evicted;
            total_evicted_bytes = total_evicted_bytes.saturating_add(rep.evicted_bytes);
            total_freed_bytes = total_freed_bytes.saturating_add(rep.freed_bytes);
            total_retained_bytes = total_retained_bytes.saturating_add(rep.retained_bytes);
            total_skipped = total_skipped.max(rep.skipped);
            self.tracked_entries.remove(victim);
        }

        // Pass 1b: Strip disposable intermediate ancestor snapshots (`attach_checkpoint`
        // or ancestor `Checkpoint` entries) on unleased chains while keeping leaf
        // conversation resume points intact.
        let snap_bytes = self.layout.snapshot_bytes() as u64;
        if shed_bytes < cap_bytes && snap_bytes > 0 {
            self.prune_dead_tracked_entries();
            let mut leaf_order = self.live_leaf_indices();
            leaf_order.sort_by_key(|&i| {
                let e = &self.tracked_entries[i];
                (e.last_access_ms, e.recency_seq)
            });
            let leaf_targets: Vec<(Namespace, Vec<u32>)> = leaf_order
                .into_iter()
                .map(|i| {
                    let e = &self.tracked_entries[i];
                    (e.namespace.clone(), e.tokens.clone())
                })
                .collect();
            for (leaf_ns, leaf_tokens) in leaf_targets {
                if shed_bytes >= cap_bytes {
                    break;
                }
                let Some(leaf_idx) = self
                    .tracked_entries
                    .iter()
                    .position(|e| e.namespace == leaf_ns && e.tokens == leaf_tokens)
                else {
                    continue;
                };
                if self.is_entry_leased(leaf_idx) {
                    continue;
                }
                let leaf_access = self.tracked_entries[leaf_idx].last_access_ms;
                // Only strip intermediate snapshots above any fork shared with other leaves
                // and above any ordinary ancestor turn.
                let mut protected_floor = 0usize;
                for (j, other) in self.tracked_entries.iter().enumerate() {
                    if j == leaf_idx || other.namespace != leaf_ns {
                        continue;
                    }
                    if leaf_tokens.starts_with(&other.tokens) {
                        if other.kind == PrefixEntryKind::Ordinary || self.is_entry_leased(j) {
                            protected_floor = protected_floor.max(other.tokens.len());
                        }
                    } else {
                        let common = leaf_tokens
                            .iter()
                            .zip(other.tokens.iter())
                            .take_while(|(a, b)| a == b)
                            .count();
                        protected_floor = protected_floor.max(common);
                    }
                }
                let mut removable_depths: Vec<usize> = self.tracked_entries[leaf_idx]
                    .intermediate_depths
                    .iter()
                    .copied()
                    .filter(|&d| d > protected_floor && d < leaf_tokens.len())
                    .collect();
                removable_depths.sort_unstable();
                removable_depths.dedup();
                if removable_depths.is_empty() {
                    continue;
                }
                let max_affords = (max_bytes.saturating_sub(shed_bytes) / snap_bytes) as usize;
                if max_affords == 0 {
                    break;
                }
                let needed = (cap_bytes.saturating_sub(shed_bytes)).div_ceil(snap_bytes) as usize;
                let drop_count = removable_depths.len().min(max_affords).min(needed.max(1));
                let kept_depths: Vec<usize> = removable_depths[drop_count..].to_vec();

                let full_match = self.cache.match_prefix(&leaf_ns, &leaf_tokens, leaf_access);
                if full_match.matched_tokens() < leaf_tokens.len() {
                    continue;
                }
                let pages = full_match.pages().to_vec();
                let leaf_snap = full_match
                    .snapshot()
                    .filter(|s| s.depth() == leaf_tokens.len())
                    .cloned();
                drop(full_match);

                let mut kept_snaps: Vec<(usize, Snapshot)> = Vec::with_capacity(kept_depths.len());
                for &d in &kept_depths {
                    let sub_match =
                        self.cache
                            .match_prefix(&leaf_ns, &leaf_tokens[..d], leaf_access);
                    if let Some(s) = sub_match.snapshot().filter(|s| s.depth() == d).cloned() {
                        kept_snaps.push((d, s));
                    }
                }

                let lock_indices: Vec<usize> = (0..self.tracked_entries.len())
                    .filter(|&j| {
                        j != leaf_idx && {
                            let other = &self.tracked_entries[j];
                            !(other.namespace == leaf_ns
                                && other.kind == PrefixEntryKind::Checkpoint
                                && other.tokens.len() > protected_floor
                                && leaf_tokens.starts_with(&other.tokens))
                        }
                    })
                    .collect();
                let leases = self.lock_entries_temporarily(&lock_indices);
                let _ = self.cache.evict_fraction(1.0)?;
                let reinsert = self.cache.insert(&leaf_ns, &leaf_tokens, &pages, leaf_snap);
                if reinsert.is_ok() {
                    for (_, snap) in kept_snaps {
                        let _ = self.cache.attach_checkpoint(&leaf_ns, &leaf_tokens, snap);
                    }
                    self.cache.touch(&leaf_ns, &leaf_tokens, leaf_access);
                }
                self.release_temporary_leases(leases);
                drop(pages);
                let reclaim = self.cache.evict_fraction(0.0)?;

                let dropped_set: HashSet<usize> =
                    removable_depths[..drop_count].iter().copied().collect();
                self.tracked_entries[leaf_idx]
                    .intermediate_depths
                    .retain(|d| !dropped_set.contains(d));
                self.tracked_entries.retain(|other| {
                    !(other.namespace == leaf_ns
                        && other.kind == PrefixEntryKind::Checkpoint
                        && dropped_set.contains(&other.tokens.len())
                        && leaf_tokens.starts_with(&other.tokens))
                });

                let stripped_bytes = snap_bytes.saturating_mul(drop_count as u64);
                shed_bytes = shed_bytes.saturating_add(stripped_bytes);
                total_evicted += drop_count;
                total_evicted_bytes = total_evicted_bytes.saturating_add(stripped_bytes);
                total_freed_bytes = total_freed_bytes.saturating_add(reclaim.freed_bytes);
            }
        }

        // Pass 2: Evict oldest unlocked `Ordinary` leaves while protecting up to
        // `max_protected_branches` distinct conversation resume points, spilling
        // unbacked `Ordinary` victims to `ColdTier` before removing them from RAM.
        loop {
            if shed_bytes >= cap_bytes {
                break;
            }
            self.prune_dead_tracked_entries();
            let leaves = self.live_leaf_indices();
            let protected = self.select_resume_point_indices(&leaves, self.max_protected_branches);
            let mut candidates: Vec<usize> = leaves
                .iter()
                .copied()
                .filter(|&i| !protected.contains(&i) && !self.is_entry_leased(i))
                .collect();
            candidates.sort_by_key(|&i| {
                let e = &self.tracked_entries[i];
                (e.last_access_ms, e.recency_seq)
            });
            let mut chosen = None;
            for cand in candidates {
                if self.entry_has_freeable_payload(cand) {
                    chosen = Some(cand);
                    break;
                }
            }
            let Some(victim) = chosen else {
                total_skipped = total_skipped.max(leaves.len());
                break;
            };
            let est_bytes = self.estimated_exclusive_entry_bytes(victim);
            if est_bytes > max_bytes.saturating_sub(shed_bytes) {
                break;
            }
            if shed_bytes > 0 && shed_bytes.saturating_add(est_bytes) > cap_bytes {
                break;
            }
            let spill_clock = self.tracked_entries[victim].last_access_ms;
            self.spill_victim_to_cold_before_evict(victim, spill_clock);
            let lock_indices: Vec<usize> = (0..self.tracked_entries.len())
                .filter(|&j| j != victim)
                .collect();
            let leases = self.lock_entries_temporarily(&lock_indices);
            let rep = self.cache.evict_fraction(1.0)?;
            self.release_temporary_leases(leases);
            if rep.evicted == 0 {
                total_skipped = total_skipped.max(rep.skipped);
                break;
            }
            shed_bytes = shed_bytes.saturating_add(rep.evicted_bytes);
            total_evicted += rep.evicted;
            total_evicted_bytes = total_evicted_bytes.saturating_add(rep.evicted_bytes);
            total_freed_bytes = total_freed_bytes.saturating_add(rep.freed_bytes);
            total_retained_bytes = total_retained_bytes.saturating_add(rep.retained_bytes);
            total_skipped = total_skipped.max(rep.skipped);
            self.tracked_entries.remove(victim);
        }

        self.prune_dead_tracked_entries();
        Ok(GcReport {
            evicted: total_evicted,
            evicted_bytes: total_evicted_bytes,
            freed_bytes: total_freed_bytes,
            retained_bytes: total_retained_bytes,
            live_bytes: self.cache.stats().live_bytes,
            skipped: total_skipped,
        })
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
        let restore = self.cache.match_prefix(namespace, tokens, now_ms);
        let matched = restore.matched_tokens();
        if matched > 0 && matched <= tokens.len() {
            self.recent_matches
                .insert((namespace.clone(), matched), tokens[..matched].to_vec());
            let seq = self.next_seq();
            for entry in &mut self.tracked_entries {
                if entry.namespace == *namespace
                    && entry.tokens.len() <= matched
                    && tokens[..matched].starts_with(&entry.tokens)
                {
                    entry.last_access_ms = now_ms;
                    entry.recency_seq = seq;
                    if entry.tokens.len() == matched {
                        entry.kind = PrefixEntryKind::Ordinary;
                    }
                }
            }
        }
        restore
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
        if matched.matched_tokens() > 0 {
            if let Some(toks) = self
                .recent_matches
                .get(&(namespace.clone(), matched.matched_tokens()))
                .cloned()
            {
                self.active_leases
                    .insert(lease.id(), (namespace.clone(), toks));
            }
        }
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

    /// Restore both tracks directly from an unpromoted [`ColdRestore`] into
    /// `model` when `hot_bytes` is temporarily saturated by externally retained
    /// pages.
    pub fn restore_cold(
        &self,
        model: &mut Model,
        matched: &ColdRestore,
    ) -> Result<ReuseTelemetry, PrefixCacheError> {
        let Some(snapshot) = matched.snapshot() else {
            return Err(PrefixCacheError::Configuration {
                what: "restore",
                reason: "this cold match carries no gated-delta snapshot".to_string(),
            });
        };
        let depth = snapshot.depth();
        self.codec
            .check(snapshot.state(), self.codec.layout_identity())?;
        let needed_pages = depth / self.layout.page_size();
        if matched.pages().len() < needed_pages {
            return Err(PrefixCacheError::Configuration {
                what: "restore",
                reason: format!(
                    "cold match holds {} pages for depth {depth}",
                    matched.pages().len()
                ),
            });
        }
        let pages = &matched.pages()[..needed_pages];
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
        for (index, page) in pages.iter().enumerate() {
            prefix::restore_page(model, &self.layout, index, page.as_bytes())?;
        }
        model
            .restore_position(depth, 0)
            .map_err(|error| PrefixCacheError::Configuration {
                what: "restore",
                reason: format!("the model could not take the restored position: {error}"),
            })?;
        let replayed = matched.depth().saturating_sub(depth);
        Ok(ReuseTelemetry {
            matched: matched.depth(),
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
        self.drain_cold_events();
        let _ = self.cache.evict_fraction(0.0);
        // Keep the parent run stamped before any budget-triggered GC pass so a
        // freshly inserted prefix (`last_access == 0` under Unix-epoch clocks)
        // is never evicted out from under its own intermediate checkpoints.
        self.cache.touch(namespace, tokens, now_ms);
        let incoming = snapshot.bytes();
        let stats = self.cache.stats();
        if stats.live_bytes.saturating_add(incoming) > self.hot_bytes {
            // Externally retained bytes remain charged in `live_bytes` even if
            // removed from the radix tree, so skip destructive GC when eviction
            // cannot possibly bring `live_bytes + incoming` within `hot_bytes`.
            if stats.retained_bytes.saturating_add(incoming) > self.hot_bytes {
                return Err(PrefixCacheError::OverBudget {
                    live: stats.live_bytes,
                    incoming,
                    budget: self.hot_bytes,
                });
            }
            self.reclaim_hot_headroom(now_ms, incoming, namespace, tokens)?;
        }
        let live = self.cache.stats().live_bytes;
        if live.saturating_add(incoming) > self.hot_bytes {
            return Err(PrefixCacheError::OverBudget {
                live,
                incoming,
                budget: self.hot_bytes,
            });
        }
        let depth = snapshot.depth();
        let attached = self.cache.attach_checkpoint(namespace, tokens, snapshot)?;
        if attached {
            self.cache.touch(namespace, tokens, now_ms);
            self.prune_dead_tracked_entries();
            let prefix_slice = &tokens[..depth];
            let mut attached_to_descendant = false;
            for entry in &mut self.tracked_entries {
                if entry.namespace == *namespace
                    && entry.tokens.len() > depth
                    && entry.tokens.starts_with(prefix_slice)
                {
                    if let Err(pos) = entry.intermediate_depths.binary_search(&depth) {
                        entry.intermediate_depths.insert(pos, depth);
                    }
                    attached_to_descendant = true;
                }
            }
            if !attached_to_descendant {
                self.record_stored_entry(
                    namespace,
                    prefix_slice,
                    now_ms,
                    PrefixEntryKind::Checkpoint,
                );
            }
        }
        Ok(attached)
    }

    /// Store a disposable intermediate checkpoint prefix so `Warn` trimming
    /// reclaims it ahead of ordinary conversation resume points.
    pub fn store_checkpoint(
        &mut self,
        namespace: &Namespace,
        tokens: &[u32],
        pages: &[PageRef],
        snapshot: Option<Snapshot>,
        now_ms: u64,
    ) -> Result<Inserted, PrefixCacheError> {
        self.store_with_kind(
            namespace,
            tokens,
            pages,
            snapshot,
            now_ms,
            PrefixEntryKind::Checkpoint,
        )
    }

    /// Store a captured prefix, or return `OverBudget` when `hot_bytes` cannot
    /// hold it.
    pub fn store(
        &mut self,
        namespace: &Namespace,
        tokens: &[u32],
        pages: &[PageRef],
        snapshot: Option<Snapshot>,
        now_ms: u64,
    ) -> Result<Inserted, PrefixCacheError> {
        self.store_with_kind(
            namespace,
            tokens,
            pages,
            snapshot,
            now_ms,
            PrefixEntryKind::Ordinary,
        )
    }

    /// Strip disposable intermediate checkpoints from unleased leaf chains
    /// oldest-first until `live_bytes + incoming <= hot_bytes`.
    ///
    /// Never strips checkpoints from a leaf that extends `preserve_tokens`
    /// under `preserve_ns` (which may be attaching checkpoints in reverse
    /// depth order right now). When `include_protected` is `false`, protected
    /// conversation resume points are skipped so older unprotected leaves are
    /// stripped or evicted first.
    fn strip_hot_intermediate_snapshots(
        &mut self,
        now_ms: u64,
        incoming: u64,
        preserve_ns: &Namespace,
        preserve_tokens: &[u32],
        include_protected: bool,
    ) -> Result<(), PrefixCacheError> {
        let snap_bytes = self.layout.snapshot_bytes() as u64;
        if snap_bytes == 0 {
            return Ok(());
        }
        self.prune_dead_tracked_entries();
        let leaves = self.live_leaf_indices();
        let protected = if include_protected {
            Vec::new()
        } else {
            self.select_resume_point_indices(&leaves, self.max_protected_branches)
        };
        let mut leaf_order: Vec<usize> = leaves
            .into_iter()
            .filter(|i| {
                let e = &self.tracked_entries[*i];
                (include_protected || !protected.contains(i))
                    && !(e.namespace == *preserve_ns && e.tokens.starts_with(preserve_tokens))
            })
            .collect();
        leaf_order.sort_by_key(|&i| {
            let e = &self.tracked_entries[i];
            (e.last_access_ms, e.recency_seq)
        });
        let leaf_targets: Vec<(Namespace, Vec<u32>)> = leaf_order
            .into_iter()
            .map(|i| {
                let e = &self.tracked_entries[i];
                (e.namespace.clone(), e.tokens.clone())
            })
            .collect();
        for (leaf_ns, leaf_tokens) in leaf_targets {
            if self.cache.stats().live_bytes.saturating_add(incoming) <= self.hot_bytes {
                return Ok(());
            }
            let Some(leaf_idx) = self
                .tracked_entries
                .iter()
                .position(|e| e.namespace == leaf_ns && e.tokens == leaf_tokens)
            else {
                continue;
            };
            if self.is_entry_leased(leaf_idx) {
                continue;
            }
            let leaf_access = self.tracked_entries[leaf_idx].last_access_ms;
            let mut protected_floor = 0usize;
            for (j, other) in self.tracked_entries.iter().enumerate() {
                if j == leaf_idx || other.namespace != leaf_ns {
                    continue;
                }
                if leaf_tokens.starts_with(&other.tokens) {
                    if other.kind == PrefixEntryKind::Ordinary || self.is_entry_leased(j) {
                        protected_floor = protected_floor.max(other.tokens.len());
                    }
                } else {
                    let common = leaf_tokens
                        .iter()
                        .zip(other.tokens.iter())
                        .take_while(|(a, b)| a == b)
                        .count();
                    protected_floor = protected_floor.max(common);
                }
            }
            if leaf_ns == *preserve_ns {
                let common = leaf_tokens
                    .iter()
                    .zip(preserve_tokens.iter())
                    .take_while(|(a, b)| a == b)
                    .count();
                protected_floor = protected_floor.max(common);
            }
            let mut removable_depths: Vec<usize> = self.tracked_entries[leaf_idx]
                .intermediate_depths
                .iter()
                .copied()
                .filter(|&d| d > protected_floor && d < leaf_tokens.len())
                .collect();
            removable_depths.sort_unstable();
            removable_depths.dedup();
            if removable_depths.is_empty() {
                continue;
            }
            let deficit = self
                .cache
                .stats()
                .live_bytes
                .saturating_add(incoming)
                .saturating_sub(self.hot_bytes);
            let needed = deficit.div_ceil(snap_bytes) as usize;
            let drop_count = removable_depths.len().min(needed.max(1));
            let kept_depths: Vec<usize> = removable_depths[drop_count..].to_vec();

            let full_match = self.cache.match_prefix(&leaf_ns, &leaf_tokens, leaf_access);
            if full_match.matched_tokens() < leaf_tokens.len() {
                continue;
            }
            let pages = full_match.pages().to_vec();
            let leaf_snap = full_match
                .snapshot()
                .filter(|s| s.depth() == leaf_tokens.len())
                .cloned();
            drop(full_match);

            let mut kept_snaps: Vec<(usize, Snapshot)> = Vec::with_capacity(kept_depths.len());
            for &d in &kept_depths {
                let sub_match = self
                    .cache
                    .match_prefix(&leaf_ns, &leaf_tokens[..d], leaf_access);
                if let Some(s) = sub_match.snapshot().filter(|s| s.depth() == d).cloned() {
                    kept_snaps.push((d, s));
                }
            }

            let lock_indices: Vec<usize> = (0..self.tracked_entries.len())
                .filter(|&j| {
                    j != leaf_idx && {
                        let other = &self.tracked_entries[j];
                        !(other.namespace == leaf_ns
                            && other.kind == PrefixEntryKind::Checkpoint
                            && other.tokens.len() > protected_floor
                            && leaf_tokens.starts_with(&other.tokens))
                    }
                })
                .collect();
            let mut leases = self.lock_entries_temporarily(&lock_indices);
            let preserve_match = self
                .cache
                .match_prefix(preserve_ns, preserve_tokens, now_ms);
            if preserve_match.matched_tokens() > 0 {
                leases.push(self.cache.lock(&preserve_match));
            }
            drop(preserve_match);
            let _ = self.cache.evict_fraction(1.0)?;
            let reinsert = self.cache.insert(&leaf_ns, &leaf_tokens, &pages, leaf_snap);
            if reinsert.is_ok() {
                for (_, snap) in kept_snaps {
                    let _ = self.cache.attach_checkpoint(&leaf_ns, &leaf_tokens, snap);
                }
                self.cache.touch(&leaf_ns, &leaf_tokens, leaf_access);
            }
            self.release_temporary_leases(leases);
            drop(pages);
            let _ = self.cache.evict_fraction(0.0)?;

            let dropped_set: HashSet<usize> =
                removable_depths[..drop_count].iter().copied().collect();
            if let Some(entry) = self
                .tracked_entries
                .iter_mut()
                .find(|e| e.namespace == leaf_ns && e.tokens == leaf_tokens)
            {
                entry
                    .intermediate_depths
                    .retain(|d| !dropped_set.contains(d));
            }
            self.tracked_entries.retain(|other| {
                !(other.namespace == leaf_ns
                    && other.kind == PrefixEntryKind::Checkpoint
                    && dropped_set.contains(&other.tokens.len())
                    && leaf_tokens.starts_with(&other.tokens))
            });
        }
        Ok(())
    }

    /// Staged hot-budget reclamation before storing an incoming prefix or
    /// checkpoint:
    /// 1. Evict standalone disposable `Checkpoint` leaves (excluding protected
    ///    conversation resume points and ancestors of `preserve_tokens`).
    /// 2. Strip disposable intermediate ancestor snapshots from unprotected
    ///    leaves while keeping protected leaves intact.
    /// 3. Evict unprotected `Ordinary` leaves oldest-first, spilling unbacked
    ///    distinct conversations to `ColdTier` (`hot_resident = false`) first.
    /// 4. Last resort: strip intermediate checkpoints on non-preserved
    ///    protected leaves, then evict the oldest protected non-ancestor leaf
    ///    after spilling it to `ColdTier`.
    /// 5. Fallback to raw `gc_with_headroom_preserving` for any untracked nodes.
    fn reclaim_hot_headroom(
        &mut self,
        now_ms: u64,
        incoming: u64,
        preserve_ns: &Namespace,
        preserve_tokens: &[u32],
    ) -> Result<(), PrefixCacheError> {
        let hot_bytes = self.hot_bytes;
        let has_headroom = |cache: &CacheTree| -> bool {
            cache.stats().live_bytes.saturating_add(incoming) <= hot_bytes
        };
        if has_headroom(&self.cache) {
            return Ok(());
        }

        let is_preserved_ancestor = |entry: &TrackedPrefixEntry| -> bool {
            entry.namespace == *preserve_ns && preserve_tokens.starts_with(&entry.tokens)
        };

        // Stage 1: Evict standalone disposable `Checkpoint` leaves.
        loop {
            if has_headroom(&self.cache) {
                return Ok(());
            }
            self.prune_dead_tracked_entries();
            let leaves = self.live_leaf_indices();
            let protected = self.select_resume_point_indices(&leaves, self.max_protected_branches);
            let mut candidates: Vec<usize> = leaves
                .iter()
                .copied()
                .filter(|&i| {
                    !protected.contains(&i)
                        && !self.is_entry_leased(i)
                        && !is_preserved_ancestor(&self.tracked_entries[i])
                        && self.tracked_entries[i].kind == PrefixEntryKind::Checkpoint
                })
                .collect();
            candidates.sort_by_key(|&i| {
                let e = &self.tracked_entries[i];
                (e.last_access_ms, e.recency_seq)
            });
            let Some(victim) = candidates
                .into_iter()
                .find(|&cand| self.entry_has_freeable_payload(cand))
            else {
                break;
            };
            let lock_indices: Vec<usize> = (0..self.tracked_entries.len())
                .filter(|&j| j != victim)
                .collect();
            let mut leases = self.lock_entries_temporarily(&lock_indices);
            let preserve_match = self
                .cache
                .match_prefix(preserve_ns, preserve_tokens, now_ms);
            if preserve_match.matched_tokens() > 0 {
                leases.push(self.cache.lock(&preserve_match));
            }
            drop(preserve_match);
            let rep = self.cache.evict_fraction(1.0)?;
            self.release_temporary_leases(leases);
            if rep.evicted == 0 {
                break;
            }
            self.tracked_entries.remove(victim);
        }

        // Stage 2: Strip disposable intermediate ancestor snapshots from
        // unprotected leaves only so active/protected branches (and the leaf
        // currently attaching checkpoints) keep their multi-turn restore points
        // while older unprotected leaves are trimmed or evicted in Stage 3 first.
        let snap_bytes = self.layout.snapshot_bytes() as u64;
        if !has_headroom(&self.cache) && snap_bytes > 0 {
            self.strip_hot_intermediate_snapshots(
                now_ms,
                incoming,
                preserve_ns,
                preserve_tokens,
                false,
            )?;
        }

        // Stage 3: Evict unprotected `Ordinary` leaves oldest-first, spilling
        // unbacked distinct conversations to `ColdTier` before eviction.
        loop {
            if has_headroom(&self.cache) {
                return Ok(());
            }
            self.prune_dead_tracked_entries();
            let leaves = self.live_leaf_indices();
            let protected = self.select_resume_point_indices(&leaves, self.max_protected_branches);
            let mut candidates: Vec<usize> = leaves
                .iter()
                .copied()
                .filter(|&i| {
                    !protected.contains(&i)
                        && !self.is_entry_leased(i)
                        && !is_preserved_ancestor(&self.tracked_entries[i])
                })
                .collect();
            candidates.sort_by_key(|&i| {
                let e = &self.tracked_entries[i];
                (e.last_access_ms, e.recency_seq)
            });
            let Some(victim) = candidates
                .into_iter()
                .find(|&cand| self.entry_has_freeable_payload(cand))
            else {
                break;
            };
            self.spill_victim_to_cold_before_evict(victim, now_ms);
            let lock_indices: Vec<usize> = (0..self.tracked_entries.len())
                .filter(|&j| j != victim)
                .collect();
            let mut leases = self.lock_entries_temporarily(&lock_indices);
            let preserve_match = self
                .cache
                .match_prefix(preserve_ns, preserve_tokens, now_ms);
            if preserve_match.matched_tokens() > 0 {
                leases.push(self.cache.lock(&preserve_match));
            }
            drop(preserve_match);
            let rep = self.cache.evict_fraction(1.0)?;
            self.release_temporary_leases(leases);
            if rep.evicted == 0 {
                break;
            }
            self.tracked_entries.remove(victim);
        }

        // Stage 4a: Before evicting a protected resume point, strip disposable
        // intermediate checkpoints on other protected leaves (never on a leaf
        // that extends `preserve_tokens`, which may be attaching checkpoints
        // in reverse depth order right now).
        if !has_headroom(&self.cache) && snap_bytes > 0 {
            self.strip_hot_intermediate_snapshots(
                now_ms,
                incoming,
                preserve_ns,
                preserve_tokens,
                true,
            )?;
        }

        // Stage 4: Last resort when the hot budget cannot hold the incoming
        // store alongside all protected conversation resume points — spill the
        // oldest protected non-ancestor leaf to `ColdTier` before evicting it.
        loop {
            if has_headroom(&self.cache) {
                return Ok(());
            }
            self.prune_dead_tracked_entries();
            let leaves = self.live_leaf_indices();
            let mut candidates: Vec<usize> = leaves
                .iter()
                .copied()
                .filter(|&i| {
                    !self.is_entry_leased(i) && !is_preserved_ancestor(&self.tracked_entries[i])
                })
                .collect();
            candidates.sort_by_key(|&i| {
                let e = &self.tracked_entries[i];
                (e.last_access_ms, e.recency_seq)
            });
            let Some(victim) = candidates
                .into_iter()
                .find(|&cand| self.entry_has_freeable_payload(cand))
            else {
                break;
            };
            self.spill_victim_to_cold_before_evict(victim, now_ms);
            let lock_indices: Vec<usize> = (0..self.tracked_entries.len())
                .filter(|&j| j != victim)
                .collect();
            let mut leases = self.lock_entries_temporarily(&lock_indices);
            let preserve_match = self
                .cache
                .match_prefix(preserve_ns, preserve_tokens, now_ms);
            if preserve_match.matched_tokens() > 0 {
                leases.push(self.cache.lock(&preserve_match));
            }
            drop(preserve_match);
            let rep = self.cache.evict_fraction(1.0)?;
            self.release_temporary_leases(leases);
            if rep.evicted == 0 {
                break;
            }
            self.tracked_entries.remove(victim);
        }

        // Stage 5: Fallback for any untracked nodes in the underlying radix tree.
        if !has_headroom(&self.cache) {
            self.cache.gc_with_headroom_preserving(
                now_ms,
                incoming,
                preserve_ns,
                preserve_tokens,
            )?;
            self.prune_dead_tracked_entries();
        }
        Ok(())
    }

    fn store_with_kind(
        &mut self,
        namespace: &Namespace,
        tokens: &[u32],
        pages: &[PageRef],
        snapshot: Option<Snapshot>,
        now_ms: u64,
        kind: PrefixEntryKind,
    ) -> Result<Inserted, PrefixCacheError> {
        self.drain_cold_events();
        let _ = self.cache.evict_fraction(0.0);
        let page_size = self.cache.config().page_size();
        let storeable = (tokens.len() / page_size) * page_size;
        let needed_pages = (storeable / page_size).min(pages.len());
        let snapshot_bytes = snapshot.as_ref().map_or(0, |state| state.bytes());
        let compute_incoming = |cache: &CacheTree| -> u64 {
            let shared_pages = if storeable > 0 {
                (cache.match_depth_hint(namespace, &tokens[..storeable]) / page_size)
                    .min(needed_pages)
            } else {
                0
            };
            pages[shared_pages..needed_pages]
                .iter()
                .map(|page| page.bytes() as u64)
                .sum::<u64>()
                .saturating_add(snapshot_bytes)
        };

        // Mark already-resident ancestor segments as recently used so any GC
        // pass below prefers evicting unrelated cold branches instead of the
        // prefix this store extends.
        self.cache.touch(namespace, tokens, now_ms);
        let mut incoming = compute_incoming(&self.cache);

        let stats = self.cache.stats();
        if stats.live_bytes.saturating_add(incoming) > self.hot_bytes {
            // Externally retained bytes stay charged in `live_bytes` even after
            // tree removal; refuse early without destroying unlocked sibling
            // branches when eviction cannot satisfy `incoming` within `hot_bytes`.
            if stats.retained_bytes.saturating_add(incoming) > self.hot_bytes {
                return Err(PrefixCacheError::OverBudget {
                    live: stats.live_bytes,
                    incoming,
                    budget: self.hot_bytes,
                });
            }
            // Reclaim headroom in staged order (disposable checkpoints,
            // intermediate snapshots, unprotected ordinary leaves spilled to
            // ColdTier, then last-resort protected leaves spilled to ColdTier)
            // while preserving any already-resident ancestor chain of `tokens`.
            self.reclaim_hot_headroom(now_ms, incoming, namespace, tokens)?;
            incoming = compute_incoming(&self.cache);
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
        if storeable > 0 {
            self.record_stored_entry(namespace, &tokens[..storeable], now_ms, kind);
        }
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
        state.last_clock_ms = state.last_clock_ms.max(now_ms);
        for event in state.tier.tick(now_ms) {
            match event {
                ColdEvent::Persisted { request, .. } => {
                    if let Some(fp) = state.in_flight_writes.remove(&request) {
                        state.persisted.retain(|existing| {
                            !(existing.digest == fp.digest && existing.depth == fp.depth)
                        });
                        state.persisted.insert(fp);
                    }
                }
                ColdEvent::WriteFailed { request, .. } => {
                    state.in_flight_writes.remove(&request);
                }
                ColdEvent::Adopted {
                    request, restore, ..
                } => {
                    if restore.invalidated() > 0 {
                        let digest = cache::cold::NamespaceDigest::of(restore.namespace());
                        state.persisted.retain(|fp| fp.digest != digest);
                    }
                    if state.outstanding == Some(request) {
                        state.outstanding = None;
                        if restore.depth() > 0 {
                            state.ready = Some(*restore);
                        }
                    }
                }
                ColdEvent::Collected { .. } => {
                    state.persisted.clear();
                }
                ColdEvent::CollectFailed { .. } | ColdEvent::WriteRatePaused { .. } => {}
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
        state.last_clock_ms = state.last_clock_ms.max(now_ms);
        if state.outstanding.is_some() {
            return true;
        }
        let cold_ns = cold_record_namespace(namespace, tokens, cache::cold::MIN_RESTORE_TOKENS);
        match self
            .cache
            .adopt_cold(&mut state.tier, &cold_ns, tokens, now_ms)
        {
            Ok(request) => {
                state.outstanding = Some(request);
                true
            }
            Err(error) => {
                metal::log_warn!(
                    metal::log::LogDomain::Cache,
                    model = self.facts.model,
                    "cold tier refused adoption: {error}"
                );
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
        let cold_ns = cold_record_namespace(namespace, tokens, cache::cold::MIN_RESTORE_TOKENS);
        if ready.namespace() != &cold_ns || !tokens.starts_with(ready.tokens()) {
            // The answer is for another request. It is dropped rather than
            // held, and the next question asks again.
            return false;
        }
        let pages = ready.pages().to_vec();
        let snapshot = ready.snapshot().cloned();
        match self.store(namespace, ready.tokens(), &pages, snapshot, now_ms) {
            Ok(_) => true,
            Err(error) => {
                metal::log_warn!(
                    metal::log::LogDomain::Cache,
                    model = self.facts.model,
                    "cold tier restore did not fit hot budget: {error}"
                );
                false
            }
        }
    }

    /// The match this request restores from, with the cold tier consulted.
    ///
    /// The cold tier holds what the tree cannot. It is asked only when the
    /// tree cannot serve the full aligned prompt, because a tree that already
    /// holds the prefix has no use for a copy of it on disk. An answer that has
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
        let grid = self.cache.config().grid().max(1);
        let query_len = (tokens.len() / grid) * grid;
        if found.matched_tokens() >= query_len {
            return found;
        }

        let hot_restorable = found.snapshot_depth().unwrap_or(0);
        let cold_ns = cold_record_namespace(namespace, tokens, cache::cold::MIN_RESTORE_TOKENS);
        let Some((suggested, has_ready, has_outstanding)) = self.cold.as_ref().map(|state| {
            (
                state
                    .tier
                    .suggested_adopt_timeout_deeper(&cold_ns, hot_restorable, query_len),
                state.ready.is_some(),
                state.outstanding.is_some(),
            )
        }) else {
            return found;
        };
        if suggested.is_none() && !has_ready && !has_outstanding {
            return found;
        }

        if has_ready && self.promote_cold(namespace, tokens, now_ms) {
            return self.match_prefix(namespace, tokens, now_ms);
        }
        if suggested.is_none()
            && self
                .cold
                .as_ref()
                .is_none_or(|state| state.outstanding.is_none())
        {
            return found;
        }

        let timeout = suggested.unwrap_or(cache::cold::MIN_ADOPT_TIMEOUT);
        let deadline = std::time::Instant::now() + timeout;

        // Drain any prior outstanding adoption within the shared deadline.
        if self
            .cold
            .as_ref()
            .is_some_and(|state| state.outstanding.is_some())
        {
            while self
                .cold
                .as_ref()
                .is_some_and(|state| state.outstanding.is_some())
                && std::time::Instant::now() < deadline
            {
                std::thread::sleep(COLD_ADOPT_POLL_INTERVAL);
                self.poll_cold(now_ms);
            }
            if self.promote_cold(namespace, tokens, now_ms) {
                return self.match_prefix(namespace, tokens, now_ms);
            }
        }

        // Issue a new adoption only when the in-memory index has a candidate and
        // time remains under the shared deadline.
        if suggested.is_some()
            && std::time::Instant::now() < deadline
            && self
                .cold
                .as_ref()
                .is_some_and(|state| state.outstanding.is_none())
            && self.ask_cold(namespace, tokens, now_ms)
        {
            while self
                .cold
                .as_ref()
                .is_some_and(|state| state.outstanding.is_some())
                && std::time::Instant::now() < deadline
            {
                std::thread::sleep(COLD_ADOPT_POLL_INTERVAL);
                self.poll_cold(now_ms);
            }
            if self.promote_cold(namespace, tokens, now_ms) {
                return self.match_prefix(namespace, tokens, now_ms);
            }
        }
        found
    }

    fn promote_or_keep_cold(
        &mut self,
        namespace: &Namespace,
        tokens: &[u32],
        hot_restorable: usize,
        now_ms: u64,
    ) -> Option<PrefixMatch> {
        let cold_ns = cold_record_namespace(namespace, tokens, cache::cold::MIN_RESTORE_TOKENS);
        let ready = {
            let state = self.cold.as_mut()?;
            let peek = state.ready.as_ref()?;
            if peek.depth() == 0 {
                let _ = state.ready.take();
                return None;
            }
            if peek.namespace() != &cold_ns || !tokens.starts_with(peek.tokens()) {
                return None;
            }
            state.ready.take()?
        };
        let pages = ready.pages().to_vec();
        let snapshot = ready.snapshot().cloned();
        match self.store(namespace, ready.tokens(), &pages, snapshot, now_ms) {
            Ok(_) => Some(PrefixMatch::Hot(
                self.match_prefix(namespace, tokens, now_ms),
            )),
            Err(PrefixCacheError::OverBudget { .. })
                if ready.snapshot().is_some_and(|s| s.depth() > hot_restorable) =>
            {
                Some(PrefixMatch::Cold(Box::new(ready)))
            }
            Err(error) => {
                metal::log_warn!(
                    metal::log::LogDomain::Cache,
                    model = self.facts.model,
                    "cold tier restore did not fit hot budget: {error}"
                );
                None
            }
        }
    }

    /// Non-blockingly consult the hot radix tree and Cold Tier SSD.
    ///
    /// Never sleeps on the caller's thread: if a deeper Cold Tier record exists
    /// on SSD and background I/O + CRC32C verification has not completed yet,
    /// initiates the asynchronous adoption (if none is outstanding) and returns
    /// [`ColdMatchPoll::Pending`] with a bounded deadline so the scheduler can
    /// keep running active decode rounds and re-poll on subsequent ticks.
    pub fn poll_match_with_cold_fallback(
        &mut self,
        namespace: &Namespace,
        tokens: &[u32],
        now_ms: u64,
        deadline: Option<std::time::Instant>,
    ) -> ColdMatchPoll {
        self.poll_cold(now_ms);
        let found = self.match_prefix(namespace, tokens, now_ms);
        let grid = self.cache.config().grid().max(1);
        let query_len = (tokens.len() / grid) * grid;
        if found.matched_tokens() >= query_len {
            return ColdMatchPoll::Ready(PrefixMatch::Hot(found));
        }

        let hot_restorable = found.snapshot_depth().unwrap_or(0);
        let cold_ns = cold_record_namespace(namespace, tokens, cache::cold::MIN_RESTORE_TOKENS);
        let Some((suggested, has_ready, has_outstanding)) = self.cold.as_ref().map(|state| {
            (
                state
                    .tier
                    .suggested_adopt_timeout_deeper(&cold_ns, hot_restorable, query_len),
                state.ready.is_some(),
                state.outstanding.is_some(),
            )
        }) else {
            return ColdMatchPoll::Ready(PrefixMatch::Hot(found));
        };
        if suggested.is_none() && !has_ready && !has_outstanding {
            return ColdMatchPoll::Ready(PrefixMatch::Hot(found));
        }

        if has_ready {
            if let Some(promoted) =
                self.promote_or_keep_cold(namespace, tokens, hot_restorable, now_ms)
            {
                return ColdMatchPoll::Ready(promoted);
            }
        }
        let now_instant = std::time::Instant::now();
        let effective_deadline = deadline
            .unwrap_or_else(|| now_instant + suggested.unwrap_or(cache::cold::MIN_ADOPT_TIMEOUT));
        if now_instant >= effective_deadline {
            return ColdMatchPoll::Ready(PrefixMatch::Hot(found));
        }

        if self
            .cold
            .as_ref()
            .is_some_and(|state| state.outstanding.is_some())
        {
            return ColdMatchPoll::Pending {
                deadline: effective_deadline,
            };
        }

        if suggested.is_some() && self.ask_cold(namespace, tokens, now_ms) {
            self.poll_cold(now_ms);
            if let Some(promoted) =
                self.promote_or_keep_cold(namespace, tokens, hot_restorable, now_ms)
            {
                return ColdMatchPoll::Ready(promoted);
            }
            if self
                .cold
                .as_ref()
                .is_some_and(|state| state.outstanding.is_some())
            {
                return ColdMatchPoll::Pending {
                    deadline: effective_deadline,
                };
            }
        }
        ColdMatchPoll::Ready(PrefixMatch::Hot(found))
    }

    /// Offer a stored hot prefix to the Cold Tier SSD.
    pub fn persist_to_cold(
        &mut self,
        namespace: &Namespace,
        tokens: &[u32],
        now_ms: u64,
    ) -> Result<(), ColdError> {
        self.poll_cold(now_ms);
        if self.cold.is_none() {
            return Ok(());
        }
        let matched = self.cache.match_prefix(namespace, tokens, now_ms);
        let depth = matched.matched_tokens();
        if depth == 0 {
            return Ok(());
        }
        if depth > tokens.len() {
            return Err(ColdError::TokensDiffer { depth });
        }
        let matched_tokens = &tokens[..depth];
        let pages = matched.pages().to_vec();
        let snapshot = matched.snapshot().cloned();
        drop(matched);
        self.submit_restore_point_to_cold(namespace, matched_tokens, &pages, snapshot, true, now_ms)
    }

    /// Persist a captured prefix directly to the Cold Tier SSD when `hot_bytes`
    /// cannot hold it in the hot radix tree (for example under `OverBudget`).
    pub fn persist_direct_to_cold(
        &mut self,
        namespace: &Namespace,
        tokens: &[u32],
        pages: &[PageRef],
        snapshot: Option<Snapshot>,
        now_ms: u64,
    ) -> Result<(), ColdError> {
        self.poll_cold(now_ms);
        if self.cold.is_none() {
            return Ok(());
        }
        let page_size = self.cache.config().page_size();
        if page_size == 0 {
            return Err(ColdError::ZeroPageSize);
        }
        let storeable = (tokens.len() / page_size) * page_size;
        let needed_pages = (storeable / page_size).min(pages.len());
        let aligned_depth = needed_pages * page_size;
        if aligned_depth == 0 {
            return Ok(());
        }
        let aligned_tokens = &tokens[..aligned_depth];
        let aligned_pages = &pages[..needed_pages];
        let aligned_snapshot = snapshot.filter(|s| s.depth() <= aligned_depth);
        self.submit_restore_point_to_cold(
            namespace,
            aligned_tokens,
            aligned_pages,
            aligned_snapshot,
            false,
            now_ms,
        )
    }

    fn hot_cold_depths(
        cache: &CacheTree,
        tracked_entries: &[TrackedPrefixEntry],
    ) -> HashMap<NamespaceDigest, usize> {
        let mut depths: HashMap<NamespaceDigest, usize> = HashMap::new();
        for entry in tracked_entries {
            if entry.tokens.len() < cache::cold::MIN_RESTORE_TOKENS {
                continue;
            }
            let live_depth = cache
                .match_depth_hint(&entry.namespace, &entry.tokens)
                .min(entry.tokens.len());
            if live_depth < cache::cold::MIN_RESTORE_TOKENS {
                continue;
            }
            let cold_ns = cold_record_namespace(
                &entry.namespace,
                &entry.tokens,
                cache::cold::MIN_RESTORE_TOKENS,
            );
            let digest = NamespaceDigest::of(&cold_ns);
            depths
                .entry(digest)
                .and_modify(|max_depth| *max_depth = (*max_depth).max(live_depth))
                .or_insert(live_depth);
        }
        depths
    }

    fn submit_restore_point_to_cold(
        &mut self,
        namespace: &Namespace,
        matched_tokens: &[u32],
        pages: &[PageRef],
        snapshot: Option<Snapshot>,
        hot_resident: bool,
        now_ms: u64,
    ) -> Result<(), ColdError> {
        const COLD_INCREMENTAL_REFRESH_STRIDE_TOKENS: usize = 16_384;

        let depth = matched_tokens.len();
        let page_size = self.cache.config().page_size();
        let grid = self.cache.config().grid();
        let cold_ns =
            cold_record_namespace(namespace, matched_tokens, cache::cold::MIN_RESTORE_TOKENS);
        let fingerprint = ColdCheckpointFingerprint::of(&cold_ns, matched_tokens);
        let Some(state) = self.cold.as_mut() else {
            return Ok(());
        };
        if state
            .in_flight_writes
            .values()
            .any(|in_flight| *in_flight == fingerprint)
        {
            return Ok(());
        }
        if state.persisted.contains(&fingerprint) {
            if state.tier.contains_record(&cold_ns, depth) {
                return Ok(());
            }
            state.persisted.remove(&fingerprint);
        }

        // Depth-monotonicity guard: never clobber a deeper published or
        // in-flight cold record in the same namespace with a shallower backup
        // (for example when a shallower ancestor leaf is evicted after a
        // deeper descendant already spilled to SSD). Hot-resident explicit
        // persists still allow same-depth sibling updates with a distinct
        // full-prefix fingerprint while blocking strictly deeper records.
        let min_blocking_depth = if hot_resident {
            depth.checked_add(1)
        } else {
            Some(depth)
        };
        if min_blocking_depth
            .is_some_and(|min_depth| state.tier.has_record_at_or_deeper(&cold_ns, min_depth))
        {
            return Ok(());
        }

        let point = cache::cold::RestorePoint::new(
            &cold_ns,
            matched_tokens,
            pages,
            snapshot,
            page_size,
            grid,
        )?;
        let demand = point.disk_demand();
        let has_recent_same_ns_record = state
            .tier
            .adopt_candidate_bytes_deeper(
                &cold_ns,
                depth.saturating_sub(COLD_INCREMENTAL_REFRESH_STRIDE_TOKENS),
                usize::MAX,
            )
            .is_some();
        let has_half_depth_same_ns_record = depth >= 2 * COLD_INCREMENTAL_REFRESH_STRIDE_TOKENS
            && state
                .tier
                .adopt_candidate_bytes_deeper(&cold_ns, depth / 2, usize::MAX)
                .is_some();

        // When `disk_quota` is full:
        // 1. If `hot_resident == true` and we already have a recent or
        //    `> depth / 2` backup on SSD, never evict another session — only
        //    supersede our own shallower record when it fits on its own and
        //    growth warrants it.
        // 2. If `hot_resident == true` with no adequate SSD backup, allow
        //    evicting our own stale records or other sessions' hot-redundant
        //    SSD copies, NEVER cold-only records belonging to evicted sessions.
        // 3. If `hot_resident == false` (hot-eviction spillover), evict own
        //    shallower records first, then other hot-resident sessions'
        //    redundant SSD copies, and only fall back to LRU cold-only records
        //    when still required.
        let reservation = match state.tier.reserve(demand) {
            Ok(reservation) => reservation,
            Err(ColdError::QuotaExceeded { .. }) if hot_resident => {
                if has_recent_same_ns_record || has_half_depth_same_ns_record {
                    if depth > COLD_INCREMENTAL_REFRESH_STRIDE_TOKENS && has_recent_same_ns_record {
                        return Ok(());
                    }
                    let same_ns_only = EvictionPolicy {
                        prefer_namespace: Some(&cold_ns),
                        hot_depths: None,
                        allow_cold_only_eviction: false,
                    };
                    match state
                        .tier
                        .reserve_evicting_with_policy(demand, same_ns_only)
                    {
                        Ok(reservation) => reservation,
                        Err(ColdError::QuotaExceeded { .. }) => return Ok(()),
                        Err(error) => return Err(error),
                    }
                } else {
                    let hot_depths = Self::hot_cold_depths(&self.cache, &self.tracked_entries);
                    let protect_cold_only = EvictionPolicy {
                        prefer_namespace: Some(&cold_ns),
                        hot_depths: Some(&hot_depths),
                        allow_cold_only_eviction: false,
                    };
                    match state
                        .tier
                        .reserve_evicting_with_policy(demand, protect_cold_only)
                    {
                        Ok(reservation) => reservation,
                        Err(ColdError::QuotaExceeded { .. }) => return Ok(()),
                        Err(error) => return Err(error),
                    }
                }
            }
            Err(ColdError::QuotaExceeded { .. }) => {
                let hot_depths = Self::hot_cold_depths(&self.cache, &self.tracked_entries);
                let spill_policy = EvictionPolicy {
                    prefer_namespace: Some(&cold_ns),
                    hot_depths: Some(&hot_depths),
                    allow_cold_only_eviction: true,
                };
                state
                    .tier
                    .reserve_evicting_with_policy(demand, spill_policy)?
            }
            Err(error) => return Err(error),
        };
        state.last_clock_ms = state.last_clock_ms.max(now_ms);
        let request = state.tier.submit(point, reservation, now_ms)?;
        state.in_flight_writes.insert(request, fingerprint);
        self.poll_cold(now_ms);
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

    /// Spill live hot-RAM leaves to SSD, flush pending Cold Tier work (up to 5
    /// seconds), and clear `v1/TRIAL` so the next model wake or process start
    /// preserves the latest persisted checkpoints.
    pub fn shutdown_cold(&mut self) {
        if self.cold.is_some() {
            let spill_clock = self.cold.as_ref().map_or(0, |s| s.last_clock_ms);
            let mut leaves = self.live_leaf_indices();
            leaves.sort_by(|&a, &b| {
                let ea = &self.tracked_entries[a];
                let eb = &self.tracked_entries[b];
                (eb.last_access_ms, eb.recency_seq).cmp(&(ea.last_access_ms, ea.recency_seq))
            });
            for idx in leaves {
                self.spill_victim_to_cold_before_evict(idx, spill_clock);
            }
        }
        let Some(mut state) = self.cold.take() else {
            return;
        };
        if state.tier.pending_entries() > 0 {
            let flush_ms = state
                .last_clock_ms
                .saturating_add(state.tier.config().write_delay_ms())
                .saturating_add(1);
            let deadline = std::time::Instant::now() + COLD_SHUTDOWN_TIMEOUT;
            while state.tier.pending_entries() > 0 && std::time::Instant::now() < deadline {
                let _ = state.tier.tick(flush_ms);
                if state.tier.pending_entries() == 0 {
                    break;
                }
                std::thread::sleep(COLD_ADOPT_POLL_INTERVAL);
            }
        }
        state.tier.shutdown();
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

impl Drop for PrefixCache {
    fn drop(&mut self) {
        self.shutdown_cold();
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
    use crate::qwen3_5_test_support::{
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

    /// Extending a resident prefix past half of `hot_bytes` only charges the
    /// newly appended pages, never double-counting the shared ancestor pages.
    #[test]
    fn storing_a_growing_prefix_past_half_budget_counts_only_new_pages() {
        let mut cache = cache_under_test(512 * 1024);
        let page_size = cache.layout().page_size();
        let page_bytes = cache.layout().page_bytes();
        let total_capacity_pages = (hot_budget(&cache) as usize) / page_bytes;
        let first_pages = (total_capacity_pages * 6) / 10;
        let grown_pages = (total_capacity_pages * 9) / 10;
        assert!(
            first_pages * 2 > total_capacity_pages && grown_pages <= total_capacity_pages,
            "fixture must exceed half budget on turn 1 and fit whole budget on turn 2"
        );

        let ns = cache.derive_namespace("agent-session");
        let tokens: Vec<u32> = (0..(grown_pages * page_size) as u32).collect();
        let pages: Vec<PageRef> = (0..grown_pages as u64)
            .map(|id| Page::new(id, vec![0u8; page_bytes]))
            .collect();

        cache
            .store(
                &ns,
                &tokens[..first_pages * page_size],
                &pages[..first_pages],
                None,
                1_000,
            )
            .expect("initial 60% prefix fits");
        cache
            .store(&ns, &tokens, &pages, None, 2_000)
            .expect("90% extension sharing 60% prefix must not double-count shared pages");
        assert!(cache.standing_covers_live());
        assert_eq!(
            cache.stats().live_bytes,
            (grown_pages * page_bytes) as u64,
            "live bytes equal the exact deduplicated prefix size"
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

    #[test]
    fn persist_to_cold_dedupes_in_flight_and_persisted_prefixes() {
        let root = Root::new("persist-dedupe");
        let layout = layout(32);
        let namespace = facts().namespace(&layout, "genie");
        let depth = 2048usize;
        let tokens: Vec<u32> = (0..depth as u32).collect();
        let page_bytes = layout.page_bytes();
        let pages: Vec<PageRef> = (0..(depth / 32))
            .map(|idx| Page::new(idx as u64, vec![5u8; page_bytes]))
            .collect();
        let snapshot = cache::restore::Snapshot::complete(
            depth,
            CacheGatedDelta {
                convolution: vec![1u8; 3 * 1536],
                recurrent: vec![2u8; 3 * 2048],
            },
        );

        let mut cache = cache_with_cold(&root, 8 << 20);
        cache
            .store(&namespace, &tokens, &pages, Some(snapshot), 0)
            .expect("store in hot tree");

        // Rapid back-to-back persist calls for the same (digest, depth) must
        // enqueue at most one cold write while in flight and after completion.
        cache
            .persist_to_cold(&namespace, &tokens, 0)
            .expect("first persist");
        cache
            .persist_to_cold(&namespace, &tokens, 0)
            .expect("duplicate in-flight persist skipped");

        for _ in 0..400 {
            cache.poll_cold(0);
            if cache.cold_counters().persisted > 0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(cache.cold_counters().persisted, 1);

        cache
            .persist_to_cold(&namespace, &tokens, 1_000)
            .expect("duplicate post-persist call skipped");
        for _ in 0..20 {
            cache.poll_cold(1_000);
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(
            cache.cold_counters().persisted,
            1,
            "already-persisted prefix must not be written a second time"
        );

        // Advancing past cold namespace expiry collects the record and clears
        // the dedupe set so subsequent persistence succeeds again.
        let expired_at = cache::cold::NAMESPACE_EXPIRY_MS + 10_000;
        for _ in 0..400 {
            cache.poll_cold(expired_at);
            if cache.cold_counters().expired > 0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(cache.cold_counters().expired, 1);

        cache
            .persist_to_cold(&namespace, &tokens, expired_at + 1)
            .expect("re-persist after collection");
        for _ in 0..400 {
            cache.poll_cold(expired_at + 1);
            if cache.cold_counters().persisted >= 2 {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(cache.cold_counters().persisted, 2);
        cache.shutdown_cold();
    }

    #[test]
    fn match_with_cold_skips_disk_adopt_on_unindexed_namespace() {
        let root = Root::new("miss-zero-wakeup");
        let layout = layout(32);
        let namespace = facts().namespace(&layout, "genie");
        let stored_tokens: Vec<u32> = (0..64).collect();
        leave_a_prefix_on_disk(&root, &namespace, &stored_tokens);

        let mut cache = cache_with_cold(&root, 512 * 1024);
        assert!(cache.cold_disk_bytes() > 0);

        // Query a completely different prefix bucket: `suggested_adopt_timeout`
        // is `None`, so `match_with_cold` must return immediately without
        // issuing a disk adoption.
        let unrelated_tokens: Vec<u32> = (10_000..10_064).collect();
        let found = cache.match_with_cold(&namespace, &unrelated_tokens, 0);
        assert_eq!(found.matched_tokens(), 0);
        assert_eq!(
            cache.cold_counters().adopted,
            0,
            "cold miss with no indexed candidate must issue zero disk adoptions"
        );
        cache.shutdown_cold();
    }

    #[test]
    fn drop_flushes_pending_cold_writes_and_clears_trial_marker() {
        let root = Root::new("drop-flushes-and-clears-trial");
        let layout = layout(32);
        let namespace = facts().namespace(&layout, "genie");
        let depth = 2048usize;
        let tokens: Vec<u32> = (0..depth as u32).collect();
        let page_bytes = layout.page_bytes();
        let pages: Vec<PageRef> = (0..(depth / 32))
            .map(|idx| Page::new(idx as u64, vec![3u8; page_bytes]))
            .collect();
        let snapshot = cache::restore::Snapshot::complete(
            depth,
            CacheGatedDelta {
                convolution: vec![1u8; 3 * 1536],
                recurrent: vec![2u8; 3 * 2048],
            },
        );

        let cold_root = {
            let mut cache = cache_with_cold(&root, 8 << 20);
            let dir = cache.cold_root().expect("cold root").to_path_buf();
            assert!(
                dir.join("v1/TRIAL").exists(),
                "live ColdTier holds TRIAL marker"
            );
            cache
                .store(&namespace, &tokens, &pages, Some(snapshot), 500)
                .expect("store in hot tree");
            cache
                .persist_to_cold(&namespace, &tokens, 500)
                .expect("enqueue cold persist");
            // Drop `PrefixCache` directly without calling `shutdown_cold()`.
            dir
        };

        assert!(
            !cold_root.join("v1/TRIAL").exists(),
            "Drop for PrefixCache must remove v1/TRIAL on clean teardown"
        );

        let mut reopened = cache_with_cold(&root, 8 << 20);
        let restored = reopened.match_with_cold(&namespace, &tokens, 1_000);
        assert_eq!(
            restored.matched_tokens(),
            depth,
            "prefix flushed on Drop must survive restart without TRIAL wipe"
        );
    }

    #[test]
    fn bucket_2048_and_full_prefix_fingerprint_preserve_sibling_branches() {
        let root = Root::new("sibling-bucket-fingerprint");
        let layout = layout(32);
        let namespace = facts().namespace(&layout, "genie");

        // 1. Prompts sharing only a short system header (< 2048 tokens) land in
        // disjoint cold buckets under `MIN_RESTORE_TOKENS` bucketing.
        let mut short_shared_a: Vec<u32> = (0..2048).collect();
        let mut short_shared_b = short_shared_a.clone();
        short_shared_a[64] = 11_111;
        short_shared_b[64] = 22_222;
        assert_ne!(
            super::cold_record_namespace(
                &namespace,
                &short_shared_a,
                cache::cold::MIN_RESTORE_TOKENS
            ),
            super::cold_record_namespace(
                &namespace,
                &short_shared_b,
                cache::cold::MIN_RESTORE_TOKENS
            ),
            "conversations diverging inside the first 2048 tokens must get disjoint cold buckets"
        );

        // 2. Two 2112-token branches sharing their first 2048 tokens share a cold
        // bucket, but `ColdCheckpointFingerprint` must NOT suppress branch B after
        // branch A persists at the same depth (2112), and a divergent sibling query
        // must NOT delete the valid persisted record on disk.
        let depth = 2112usize;
        let branch_a: Vec<u32> = (0..depth as u32).collect();
        let mut branch_b = branch_a.clone();
        branch_b[2080] = 77_777;
        let mut branch_c = branch_a.clone();
        branch_c[2080] = 88_888;

        let page_bytes = layout.page_bytes();
        let make_pages = |fill: u8| -> Vec<PageRef> {
            (0..(depth / 32))
                .map(|idx| Page::new(idx as u64, vec![fill; page_bytes]))
                .collect()
        };
        let make_snap = |d: usize| {
            cache::restore::Snapshot::complete(
                d,
                CacheGatedDelta {
                    convolution: vec![1u8; 3 * 1536],
                    recurrent: vec![2u8; 3 * 2048],
                },
            )
        };

        let mut cache = cache_with_cold(&root, 16 << 20);
        cache
            .store(
                &namespace,
                &branch_a,
                &make_pages(0xaa),
                Some(make_snap(depth)),
                100,
            )
            .expect("store branch A");
        cache
            .persist_to_cold(&namespace, &branch_a, 100)
            .expect("persist branch A");
        for _ in 0..400 {
            cache.poll_cold(100);
            if cache.cold_counters().persisted >= 1 {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(cache.cold_counters().persisted, 1);

        // Branch B has identical `(digest, depth)` as Branch A, so old `(digest, depth)`
        // deduplication suppressed it. Full-prefix `ColdCheckpointFingerprint` lets B persist.
        cache
            .store(
                &namespace,
                &branch_b,
                &make_pages(0xbb),
                Some(make_snap(depth)),
                200,
            )
            .expect("store branch B");
        cache
            .persist_to_cold(&namespace, &branch_b, 200)
            .expect("persist branch B");
        for _ in 0..400 {
            cache.poll_cold(200);
            if cache.cold_counters().persisted >= 2 {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(
            cache.cold_counters().persisted,
            2,
            "sibling branch at same depth must not be suppressed by ColdCheckpointFingerprint"
        );

        // Evict hot cache, query divergent sibling C (which misses on `TokensDiffer`),
        // then query B and confirm B's checkpoint was preserved intact on disk!
        cache.evict_fraction(1.0).expect("evict hot tree");
        let miss_c = cache.match_with_cold(&namespace, &branch_c, 300);
        assert_eq!(miss_c.matched_tokens(), 0);
        assert_eq!(cache.cold_counters().invalidated, 0);

        let hit_b = cache.match_with_cold(&namespace, &branch_b, 400);
        assert_eq!(
            hit_b.matched_tokens(),
            depth,
            "branch B must remain intact on disk after sibling C missed with TokensDiffer"
        );
    }

    #[test]
    fn match_with_cold_restores_in_flight_checkpoint_after_hot_eviction_and_flushes_on_shutdown() {
        let root = Root::new("prefix-cache-inflight-raw-shutdown");
        let layout = layout(32);
        let namespace = facts().namespace(&layout, "genie");
        let page_size = 32usize;
        let depth = cache::cold::MIN_RESTORE_TOKENS; // 2048 tokens = 64 pages
        let pages_len = depth / page_size;
        let tokens: Vec<u32> = (0..depth as u32).map(|i| 500 + i).collect();
        let page_bytes = layout.page_bytes();
        let pages: Vec<PageRef> = (0..pages_len)
            .map(|idx| Page::new(idx as u64, vec![(idx & 0xff) as u8; page_bytes]))
            .collect();
        let make_snap = |d: usize| {
            cache::restore::Snapshot::complete(
                d,
                CacheGatedDelta {
                    convolution: vec![1u8; 3 * 1536],
                    recurrent: vec![2u8; 3 * 2048],
                },
            )
        };

        {
            let mut cache = cache_with_cold(&root, 16 << 20);
            let t0 = std::time::Instant::now();
            cache
                .store(&namespace, &tokens, &pages, Some(make_snap(depth)), 100)
                .expect("hot store");
            for sub_page in 1..pages_len {
                let sub_d = sub_page * page_size;
                cache
                    .attach_checkpoint(&namespace, &tokens[..sub_d], make_snap(sub_d), 100)
                    .expect("intermediate checkpoint");
            }
            cache
                .persist_to_cold(&namespace, &tokens, 100)
                .expect("async cold enqueue");
            let enqueue_ms = t0.elapsed().as_secs_f64() * 1000.0;
            assert!(
                enqueue_ms < 250.0,
                "foreground store + 63 intermediate checkpoints + async cold enqueue took {enqueue_ms:.2}ms"
            );

            // Evict 100% of hot cache immediately after `persist_to_cold`!
            cache.evict_fraction(1.0).expect("evict hot tree");
            assert_eq!(
                cache
                    .match_prefix(&namespace, &tokens, 110)
                    .matched_tokens(),
                0
            );

            // Read-after-write MUST hit immediately (via in-flight buffer or disk)!
            let restored = cache.match_with_cold(&namespace, &tokens, 120);
            assert_eq!(restored.matched_tokens(), depth);
            assert_eq!(restored.snapshot_depth(), Some(depth));

            // Clean shutdown flushes pending cold writes and clears `v1/TRIAL`.
            cache.shutdown_cold();
        }

        // Reopen fresh cache: flushed checkpoint survives on SSD!
        let mut reopened = cache_with_cold(&root, 16 << 20);
        let restored_disk = reopened.match_with_cold(&namespace, &tokens, 20_000);
        assert_eq!(restored_disk.matched_tokens(), depth);
        assert_eq!(restored_disk.snapshot_depth(), Some(depth));
        reopened.shutdown_cold();
    }

    #[test]
    fn store_and_attach_checkpoint_preserve_own_unpinned_ancestor_under_concurrent_pin() {
        let text = fixture();
        let layout = StateLayout::new(&text, 128, 32).expect("legal layout");
        let page_bytes = layout.page_bytes();
        let snap_bytes = layout.snapshot_bytes();
        let make_snap = |d: usize| {
            cache::restore::Snapshot::complete(
                d,
                CacheGatedDelta {
                    convolution: vec![1u8; 3 * 1536],
                    recurrent: vec![2u8; 3 * 2048],
                },
            )
        };
        // Budget fits 4 pages + 2 snapshots (>= 128-token context minimum = 4 pages + 1 snap,
        // and exact sum of Branch A = 2 pages + 1 snap plus Branch B = 2 pages + 1 snap).
        let hot_bytes = (4 * page_bytes + 2 * snap_bytes) as u64;
        let config = PrefixCacheConfig {
            page_size: 32,
            gdn_chunk: 1,
            hot_bytes,
            ttl_ms: 60_000,
            admission_total_bytes: hot_bytes * 4,
            admission_session_bytes: hot_bytes * 4,
            salt: "genie".to_string(),
            cold_dir: None,
            cold_disk_quota: None,
        };
        let mut cache = PrefixCache::new(&config, &facts(), &text, 128).expect("prefix cache");
        let ns = cache.derive_namespace("genie");

        // Branch A (64 tokens = 2 pages) stored and pinned by an active RestoreGuard.
        let toks_a: Vec<u32> = (1_000..1_064).collect();
        let pages_a: Vec<PageRef> = (0..2)
            .map(|i| Page::new(i, vec![0xa0 + i as u8; page_bytes]))
            .collect();
        cache
            .store(&ns, &toks_a, &pages_a, Some(make_snap(64)), 100)
            .expect("store branch A");
        let matched_a = cache.match_prefix(&ns, &toks_a, 110);
        let mut guard_a = cache.begin(&ns, &matched_a);

        // Branch B ancestor (64 tokens = 2 pages) stored and unpinned, filling hot_bytes.
        let toks_b_anc: Vec<u32> = (2_000..2_064).collect();
        let pages_b_anc: Vec<PageRef> = (0..2)
            .map(|i| Page::new(10 + i, vec![0xb0 + i as u8; page_bytes]))
            .collect();
        cache
            .store(&ns, &toks_b_anc, &pages_b_anc, Some(make_snap(64)), 200)
            .expect("store branch B ancestor");
        assert_eq!(cache.live_bytes(), hot_bytes);

        // Extending Branch B to 96 tokens (+1 page + 1 snapshot) exceeds `hot_bytes` because
        // Branch A is pinned. `store` must refuse cleanly with `OverBudget` using the SMALL
        // delta `incoming` (1 page + 1 snap) and MUST NOT evict Branch B's 64-token ancestor!
        let mut toks_b_ext = toks_b_anc.clone();
        toks_b_ext.extend(2_064..2_096);
        let mut pages_b_ext = pages_b_anc.clone();
        pages_b_ext.push(Page::new(12, vec![0xb2; page_bytes]));
        let err = cache
            .store(&ns, &toks_b_ext, &pages_b_ext, Some(make_snap(96)), 300)
            .expect_err("over budget while sibling A is pinned");
        match err {
            PrefixCacheError::OverBudget { incoming, .. } => {
                assert_eq!(
                    incoming,
                    (page_bytes + snap_bytes) as u64,
                    "incoming must remain the 1-page delta rather than exploding after self-eviction"
                );
            }
            other => panic!("expected OverBudget, got {other:?}"),
        }
        assert_eq!(
            cache.match_prefix(&ns, &toks_b_ext, 310).matched_tokens(),
            64,
            "Branch B's 64-token ancestor prefix must remain resident in the hot cache"
        );

        // Likewise `attach_checkpoint` at depth 32 on Branch B must not self-evict Branch B!
        let attach_err = cache
            .attach_checkpoint(&ns, &toks_b_anc, make_snap(32), 320)
            .expect_err("attach over budget while sibling A is pinned");
        assert!(matches!(attach_err, PrefixCacheError::OverBudget { .. }));
        assert_eq!(
            cache.match_prefix(&ns, &toks_b_anc, 330).matched_tokens(),
            64,
            "attach_checkpoint must preserve Branch B's resident prefix"
        );

        guard_a.settle(&mut cache).expect("settle guard A");
    }

    #[test]
    fn persist_to_cold_skips_minor_incremental_overwrite_when_disk_quota_is_full() {
        let cold_dir = std::env::temp_dir().join(format!(
            "engine-cold-incremental-preserve-sibling-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&cold_dir);
        std::fs::create_dir_all(&cold_dir).expect("cold dir");

        let text = fixture();
        let layout = StateLayout::new(&text, 4_096, 32).expect("legal layout");
        let page_bytes = layout.page_bytes();
        let snap_bytes = layout.snapshot_bytes();
        let make_pages = |seed: u64, count: usize| -> Vec<PageRef> {
            (0..count)
                .map(|idx| Page::new(seed + idx as u64, vec![(idx & 0xff) as u8; page_bytes]))
                .collect()
        };
        let make_snap = |d: usize| {
            cache::restore::Snapshot::complete(
                d,
                CacheGatedDelta {
                    convolution: vec![1u8; 3 * 1536],
                    recurrent: vec![2u8; 3 * 2048],
                },
            )
        };

        let base_depth = cache::cold::MIN_RESTORE_TOKENS; // 2048 tokens = 64 pages
        let conv_a_t1: Vec<u32> = (10_000..10_000 + base_depth as u32).collect();
        let conv_b_t1: Vec<u32> = (50_000..50_000 + base_depth as u32).collect();

        // Size disk quota to fit two 2048-token records cleanly, but NOT a third 2304-token record.
        let one_record_approx = (64 * page_bytes + snap_bytes + 16 * 1024) as u64;
        let disk_quota = one_record_approx * 2 + 32 * 1024;
        let config = PrefixCacheConfig {
            page_size: 32,
            gdn_chunk: 1,
            hot_bytes: 32 << 20,
            ttl_ms: 60_000,
            admission_total_bytes: 64 << 20,
            admission_session_bytes: 64 << 20,
            salt: "genie".to_string(),
            cold_dir: None,
            cold_disk_quota: None,
        };
        let cold = super::ColdCacheConfig {
            root: cold_dir.clone(),
            disk_quota,
        };
        let mut cache = PrefixCache::new_with_cold(&config, &facts(), &text, 4_096, Some(&cold))
            .expect("cache");
        let namespace = cache.derive_namespace("genie");

        // Persist Conversation B (warmup, t=100) and Conversation A (t=200).
        cache
            .store(
                &namespace,
                &conv_b_t1,
                &make_pages(1_000, 64),
                Some(make_snap(base_depth)),
                100,
            )
            .expect("store B");
        cache
            .persist_to_cold(&namespace, &conv_b_t1, 100)
            .expect("persist B");
        cache
            .store(
                &namespace,
                &conv_a_t1,
                &make_pages(2_000, 64),
                Some(make_snap(base_depth)),
                200,
            )
            .expect("store A");
        cache
            .persist_to_cold(&namespace, &conv_a_t1, 200)
            .expect("persist A");
        for _ in 0..400 {
            cache.poll_cold(200);
            if cache.cold_counters().persisted >= 2 {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(cache.cold_counters().persisted, 2);

        // Conversation A advances by +256 tokens (2304 tokens, well within 16K refresh stride).
        // Disk quota cannot fit a 3rd record without evicting Conversation B; `persist_to_cold`
        // must skip the minor refresh and preserve Conversation B on SSD!
        let mut conv_a_t2 = conv_a_t1.clone();
        conv_a_t2.extend(30_000..30_256);
        cache
            .store(
                &namespace,
                &conv_a_t2,
                &make_pages(2_000, 72),
                Some(make_snap(base_depth + 256)),
                300,
            )
            .expect("store A turn 2");
        cache
            .persist_to_cold(&namespace, &conv_a_t2, 300)
            .expect("minor incremental cold persist coalesced");

        cache.evict_fraction(1.0).expect("evict hot cache");
        let restored_b = cache.match_with_cold(&namespace, &conv_b_t1, 400);
        assert_eq!(
            restored_b.matched_tokens(),
            base_depth,
            "Conversation B's cold checkpoint must survive Conversation A's minor hot turn"
        );
        cache.shutdown_cold();
        let _ = std::fs::remove_dir_all(&cold_dir);
    }

    #[test]
    fn over_budget_store_preserves_retained_sibling_and_spills_direct_to_cold() {
        let cold_dir = std::env::temp_dir().join(format!(
            "engine-overbudget-direct-cold-spill-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&cold_dir);
        std::fs::create_dir_all(&cold_dir).expect("cold dir");

        let text = fixture();
        let depth = cache::cold::MIN_RESTORE_TOKENS; // 2048 tokens = 64 pages
        let layout = StateLayout::new(&text, depth + 64, 32).expect("legal layout");
        let page_bytes = layout.page_bytes();
        let snap_bytes = layout.snapshot_bytes();
        let one_prefix_bytes = (64 * page_bytes + snap_bytes) as u64;
        let hot_bytes = store_bytes(&layout);
        assert!(
            hot_bytes < one_prefix_bytes * 2,
            "hot budget must hold one full prefix but not two simultaneous prefixes"
        );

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
        let cold = super::ColdCacheConfig {
            root: cold_dir.clone(),
            disk_quota: one_prefix_bytes * 4,
        };
        let mut cache =
            PrefixCache::new_with_cold(&config, &facts(), &text, depth + 64, Some(&cold))
                .expect("cache");
        let namespace = cache.derive_namespace("genie");

        let make_pages = |seed: u64, fill: u8| -> Vec<PageRef> {
            (0..64)
                .map(|idx| Page::new(seed + idx, vec![fill.wrapping_add(idx as u8); page_bytes]))
                .collect()
        };
        let make_snap = |fill: u8| {
            cache::restore::Snapshot::complete(
                depth,
                CacheGatedDelta {
                    convolution: vec![fill; 3 * 1536],
                    recurrent: vec![fill.wrapping_add(1); 3 * 2048],
                },
            )
        };

        let conv_a: Vec<u32> = (10_000..10_000 + depth as u32).collect();
        let conv_b: Vec<u32> = (50_000..50_000 + depth as u32).collect();

        cache
            .store(
                &namespace,
                &conv_a,
                &make_pages(1_000, 0x11),
                Some(make_snap(0x21)),
                100,
            )
            .expect("store A in hot cache");
        // Hold an external `Restore` on Conversation A so its bytes are retained.
        let retained_a = cache.match_prefix(&namespace, &conv_a, 110);
        assert_eq!(retained_a.matched_tokens(), depth);

        // Conversation B exceeds `hot_bytes` while A is externally retained:
        // `store` must return `OverBudget` WITHOUT evicting Conversation A's
        // radix-tree branch, and `persist_direct_to_cold` must spill B to SSD.
        let pages_b = make_pages(5_000, 0x55);
        let snap_b = make_snap(0x65);
        let err = cache
            .store(&namespace, &conv_b, &pages_b, Some(snap_b.clone()), 200)
            .expect_err("B must be refused by hot budget while A is retained");
        assert!(matches!(err, PrefixCacheError::OverBudget { .. }));
        assert_eq!(
            cache.match_depth_hint(&namespace, &conv_a),
            depth,
            "failing OverBudget store must not destroy Conversation A's hot radix branch"
        );

        cache
            .persist_direct_to_cold(&namespace, &conv_b, &pages_b, Some(snap_b), 200)
            .expect("spill OverBudget prefix directly to Cold Tier");
        for _ in 0..400 {
            cache.poll_cold(200);
            if cache.cold_counters().persisted >= 1 {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(cache.cold_counters().persisted, 1);

        // Even while Conversation A remains retained in `hot_bytes`, a follow-up
        // turn on Conversation B must recover all `depth` tokens via direct Cold
        // Tier fallback instead of suffering a cold miss.
        let mut conv_b_next = conv_b.clone();
        conv_b_next.extend(90_000..90_064);
        let mut adopt_deadline = None;
        let fallback_hit = loop {
            match cache.poll_match_with_cold_fallback(&namespace, &conv_b_next, 300, adopt_deadline)
            {
                super::ColdMatchPoll::Ready(found) => break found,
                super::ColdMatchPoll::Pending { deadline } => {
                    adopt_deadline = Some(deadline);
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
        };
        assert_eq!(fallback_hit.matched_tokens(), depth);
        assert_eq!(fallback_hit.snapshot_depth(), Some(depth));
        assert!(matches!(fallback_hit, super::PrefixMatch::Cold(_)));
        drop(fallback_hit);

        // Once Conversation A's external handle drops and hot cache clears,
        // `match_with_cold` promotes Conversation B cleanly into the hot tree.
        drop(retained_a);
        cache.evict_fraction(1.0).expect("evict hot cache");
        let promoted_b = cache.match_with_cold(&namespace, &conv_b_next, 400);
        assert_eq!(promoted_b.matched_tokens(), depth);
        assert_eq!(promoted_b.snapshot_depth(), Some(depth));

        cache.shutdown_cold();
        let _ = std::fs::remove_dir_all(&cold_dir);
    }

    #[test]
    fn evict_warn_bytes_sheds_disposable_checkpoints_before_ordinary_and_keeps_resume_point() {
        use crate::qwen3_5_test_support as test_support;

        let layout = test_support::layout(32);
        let page_bytes = layout.page_bytes();
        let conv_bytes = layout.convolution_bytes();
        let rec_bytes = layout.recurrent_bytes();
        let snap_bytes = (conv_bytes + rec_bytes) as u64;
        let unit = page_bytes as u64 + snap_bytes;
        let mut cache = test_support::cache_under_test(24 * unit);
        let ns = cache.derive_namespace("genie");

        let make_snap = |depth: usize, fill: u8| {
            cache::restore::Snapshot::complete(
                depth,
                cache::restore::GatedDelta::new(vec![fill; conv_bytes], vec![fill; rec_bytes])
                    .expect("valid snapshot"),
            )
        };

        // 1. Old ordinary branch (`32` tokens, `t = 10`).
        let old_branch: Vec<u32> = (1_000..1_032).collect();
        let old_pages = [cache::page::Page::new(1, vec![1u8; page_bytes])];
        cache
            .store(&ns, &old_branch, &old_pages, Some(make_snap(32, 1)), 10)
            .expect("store old ordinary branch");

        // 2. Standalone disposable checkpoint leaf (`32` tokens, `t = 20` — newer than
        //    `old_branch`, yet still evicted BEFORE `old_branch` because it is disposable).
        let ckpt_leaf: Vec<u32> = (2_000..2_032).collect();
        let ckpt_pages = [cache::page::Page::new(2, vec![2u8; page_bytes])];
        cache
            .store_checkpoint(&ns, &ckpt_leaf, &ckpt_pages, Some(make_snap(32, 2)), 20)
            .expect("store disposable checkpoint leaf");

        // 3. Newest ordinary conversation branch (`96` tokens = 3 pages, `t = 30`) with
        //    two intermediate `attach_checkpoint` snapshots at `32` and `64`.
        let resume_branch: Vec<u32> = (3_000..3_096).collect();
        let resume_pages = [
            cache::page::Page::new(3, vec![3u8; page_bytes]),
            cache::page::Page::new(4, vec![4u8; page_bytes]),
            cache::page::Page::new(5, vec![5u8; page_bytes]),
        ];
        cache
            .store(
                &ns,
                &resume_branch,
                &resume_pages,
                Some(make_snap(96, 3)),
                30,
            )
            .expect("store newest ordinary branch");
        assert!(cache
            .attach_checkpoint(&ns, &resume_branch[..32], make_snap(32, 4), 30)
            .expect("attach intermediate checkpoint 32"));
        assert!(cache
            .attach_checkpoint(&ns, &resume_branch[..64], make_snap(64, 5), 30)
            .expect("attach intermediate checkpoint 64"));

        assert_eq!(cache.resume_point(), Some((&ns, resume_branch.as_slice())));

        // Pass 1a: Shed `unit` bytes -> evicts `ckpt_leaf` first; `old_branch` and
        // `resume_branch` both survive intact.
        let r1 = cache
            .evict_warn_bytes(unit, 1024 * 1024 * 1024)
            .expect("pass 1a warn trim");
        assert!(r1.evicted >= 1);
        assert_eq!(cache.match_depth_hint(&ns, &ckpt_leaf), 0);
        assert_eq!(cache.match_depth_hint(&ns, &old_branch), 32);
        assert_eq!(cache.match_depth_hint(&ns, &resume_branch), 96);

        // Pass 1b: Shed `2 * snap_bytes` -> strips the two intermediate checkpoints on
        // `resume_branch` before touching `old_branch`, while keeping `resume_branch`
        // leaf at depth `96` completely restore-capable.
        let r2 = cache
            .evict_warn_bytes(2 * snap_bytes, 1024 * 1024 * 1024)
            .expect("pass 1b intermediate snapshot strip");
        assert_eq!(r2.evicted, 2);
        assert_eq!(cache.match_depth_hint(&ns, &old_branch), 32);
        let m32 = cache.match_prefix(&ns, &resume_branch[..32], 31);
        assert!(
            m32.snapshot().is_none(),
            "intermediate snapshot at 32 stripped"
        );
        drop(m32);
        let m96 = cache.match_prefix(&ns, &resume_branch, 31);
        assert_eq!(m96.matched_tokens(), 96);
        assert_eq!(m96.snapshot().map(|s| s.depth()), Some(96));
        drop(m96);

        // Pass 2: Even when asked to shed up to 1 GiB, `old_branch` is evicted while
        // `resume_branch` (`keepResumePoint`) survives unharmed.
        let r3 = cache
            .evict_warn_bytes(1024 * 1024 * 1024, 1024 * 1024 * 1024)
            .expect("pass 2 ordinary trim");
        assert!(r3.evicted >= 1);
        assert_eq!(cache.match_depth_hint(&ns, &old_branch), 0);
        assert_eq!(cache.match_depth_hint(&ns, &resume_branch), 96);
        assert_eq!(cache.resume_point(), Some((&ns, resume_branch.as_slice())));

        // Repeated Warn with only `keepResumePoint` left evicts zero entries.
        let r4 = cache
            .evict_warn_bytes(1024 * 1024 * 1024, 1024 * 1024 * 1024)
            .expect("keepResumePoint protected");
        assert_eq!(r4.evicted, 0);
        assert_eq!(cache.match_depth_hint(&ns, &resume_branch), 96);
    }

    #[test]
    fn multi_session_protection_preserves_concurrent_sessions_and_spills_evicted_ordinary_to_cold()
    {
        let cold_dir =
            std::env::temp_dir().join(format!("engine-multi-session-spill-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&cold_dir);
        std::fs::create_dir_all(&cold_dir).expect("cold dir");

        let text = fixture();
        let depth = cache::cold::MIN_RESTORE_TOKENS; // 2048 tokens = 64 pages
        let layout = StateLayout::new(&text, 4_096, 32).expect("legal layout");
        let page_bytes = layout.page_bytes();
        let snap_bytes = layout.snapshot_bytes();
        let one_prefix_bytes = (64 * page_bytes + snap_bytes) as u64;
        // Budget fits ~3 full 2048-token sessions cleanly, plus room for a 4th only after eviction.
        let hot_bytes = (one_prefix_bytes * 3 + snap_bytes as u64 * 2).max(store_bytes(&layout));

        let config = PrefixCacheConfig {
            page_size: 32,
            gdn_chunk: 1,
            hot_bytes,
            ttl_ms: 60_000,
            admission_total_bytes: hot_bytes * 4,
            admission_session_bytes: hot_bytes * 4,
            salt: "genie".to_string(),
            cold_dir: None,
            cold_disk_quota: None,
        };
        let cold = super::ColdCacheConfig {
            root: cold_dir.clone(),
            disk_quota: one_prefix_bytes * 8,
        };
        let mut cache = PrefixCache::new_with_cold(&config, &facts(), &text, 4_096, Some(&cold))
            .expect("cache")
            .with_max_protected_branches(2);
        let ns = cache.derive_namespace("genie");

        let make_pages = |seed: u64, count: usize, fill: u8| -> Vec<PageRef> {
            (0..count)
                .map(|idx| {
                    Page::new(
                        seed + idx as u64,
                        vec![fill.wrapping_add(idx as u8); page_bytes],
                    )
                })
                .collect()
        };
        let make_snap = |d: usize, fill: u8| {
            cache::restore::Snapshot::complete(
                d,
                CacheGatedDelta {
                    convolution: vec![fill; 3 * 1536],
                    recurrent: vec![fill.wrapping_add(1); 3 * 2048],
                },
            )
        };

        let s3: Vec<u32> = (10_000..10_000 + depth as u32).collect();
        let s2: Vec<u32> = (40_000..40_000 + depth as u32).collect();
        let s1: Vec<u32> = (70_000..70_000 + depth as u32).collect();

        // Store Session-3 (oldest), Session-2, and Session-1 (newest) WITHOUT
        // calling `persist_to_cold` explicitly (all unbacked in RAM!).
        cache
            .store(
                &ns,
                &s3,
                &make_pages(1_000, 64, 0x10),
                Some(make_snap(depth, 1)),
                100,
            )
            .expect("store s3");
        cache
            .store(
                &ns,
                &s2,
                &make_pages(2_000, 64, 0x20),
                Some(make_snap(depth, 2)),
                200,
            )
            .expect("store s2");
        cache
            .store(
                &ns,
                &s1,
                &make_pages(3_000, 64, 0x30),
                Some(make_snap(depth, 3)),
                300,
            )
            .expect("store s1");

        // With `max_protected_branches == 2`, BOTH Session-1 and Session-2 are
        // protected resume points (not just Session-1!).
        let protected = cache.resume_points();
        assert_eq!(protected.len(), 2);
        assert!(protected.iter().any(|(_, toks)| *toks == s1.as_slice()));
        assert!(protected.iter().any(|(_, toks)| *toks == s2.as_slice()));

        // `evict_warn_bytes` evicts Session-3 while keeping BOTH Session-1 AND
        // Session-2 hot in RAM, AND spills unbacked Session-3 to ColdTier first!
        let warn_rep = cache
            .evict_warn_bytes(one_prefix_bytes * 4, one_prefix_bytes * 4)
            .expect("warn eviction");
        assert!(warn_rep.evicted >= 1);
        assert_eq!(
            cache.match_depth_hint(&ns, &s3),
            0,
            "Session-3 evicted from hot RAM"
        );
        assert_eq!(
            cache.match_depth_hint(&ns, &s2),
            depth,
            "Session-2 protected in hot RAM"
        );
        assert_eq!(
            cache.match_depth_hint(&ns, &s1),
            depth,
            "Session-1 protected in hot RAM"
        );

        for _ in 0..400 {
            cache.poll_cold(400);
            if cache.cold_counters().persisted >= 1 {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(
            cache.cold_counters().persisted >= 1,
            "evicted unbacked Session-3 must have spilled to ColdTier before hot removal"
        );

        // Now store Session-4 overflowing `hot_bytes`: staged hot-budget GC must
        // spill the evicted protected Session-2 leaf to ColdTier before removing
        // it from RAM so Session-2 is never lost!
        let s4: Vec<u32> = (100_000..100_000 + depth as u32).collect();
        let s5: Vec<u32> = (130_000..130_000 + depth as u32).collect();
        cache
            .store(
                &ns,
                &s4,
                &make_pages(4_000, 64, 0x40),
                Some(make_snap(depth, 4)),
                500,
            )
            .expect("store s4");
        cache
            .store(
                &ns,
                &s5,
                &make_pages(5_000, 64, 0x50),
                Some(make_snap(depth, 5)),
                600,
            )
            .expect("store s5 overflowing hot_bytes");

        for _ in 0..400 {
            cache.poll_cold(700);
            if cache.cold_counters().persisted >= 2 {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(
            cache.cold_counters().persisted >= 2,
            "hot-budget GC must spill unbacked evicted Session-2 to ColdTier"
        );

        // Verify Session-2 restores cleanly from ColdTier via non-blocking poll!
        let mut deadline = None;
        let s2_restored = loop {
            match cache.poll_match_with_cold_fallback(&ns, &s2, 800, deadline) {
                super::ColdMatchPoll::Ready(found) => break found,
                super::ColdMatchPoll::Pending { deadline: dl } => {
                    deadline = Some(dl);
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
        };
        assert_eq!(s2_restored.matched_tokens(), depth);
        assert_eq!(s2_restored.snapshot_depth(), Some(depth));

        cache.shutdown_cold();
        let _ = std::fs::remove_dir_all(&cold_dir);
    }

    #[test]
    fn submit_restore_point_to_cold_supersedes_same_namespace_without_evicting_sibling() {
        let cold_dir = std::env::temp_dir().join(format!(
            "engine-cold-same-ns-supersede-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&cold_dir);
        std::fs::create_dir_all(&cold_dir).expect("cold dir");

        let text = fixture();
        let layout = StateLayout::new(&text, 4_096, 32).expect("legal layout");
        let page_bytes = layout.page_bytes();
        let snap_bytes = layout.snapshot_bytes();
        let make_pages = |seed: u64, count: usize| -> Vec<PageRef> {
            (0..count)
                .map(|idx| Page::new(seed + idx as u64, vec![(idx & 0xff) as u8; page_bytes]))
                .collect()
        };
        let make_snap = |d: usize| {
            cache::restore::Snapshot::complete(
                d,
                CacheGatedDelta {
                    convolution: vec![1u8; 3 * 1536],
                    recurrent: vec![2u8; 3 * 2048],
                },
            )
        };

        let base_depth = cache::cold::MIN_RESTORE_TOKENS; // 2048 tokens = 64 pages
        let deeper_depth = base_depth + 1_024; // 3072 tokens = 96 pages
        let conv_b: Vec<u32> = (10_000..10_000 + base_depth as u32).collect();
        let conv_a_t1: Vec<u32> = (50_000..50_000 + base_depth as u32).collect();
        let mut conv_a_t2 = conv_a_t1.clone();
        conv_a_t2.extend(80_000..80_000 + 1_024);

        let rec_2048 = (64 * page_bytes + snap_bytes + 16 * 1024) as u64;
        let rec_3072 = (96 * page_bytes + snap_bytes + 16 * 1024) as u64;
        // Quota fits conv_b (2048) + conv_a_t2 (3072), but NOT conv_b + conv_a_t1 + conv_a_t2.
        let disk_quota = rec_2048 + rec_3072 + 64 * 1024;
        let config = PrefixCacheConfig {
            page_size: 32,
            gdn_chunk: 1,
            hot_bytes: 32 << 20,
            ttl_ms: 60_000,
            admission_total_bytes: 64 << 20,
            admission_session_bytes: 64 << 20,
            salt: "genie".to_string(),
            cold_dir: None,
            cold_disk_quota: None,
        };
        let cold = super::ColdCacheConfig {
            root: cold_dir.clone(),
            disk_quota,
        };
        let mut cache = PrefixCache::new_with_cold(&config, &facts(), &text, 4_096, Some(&cold))
            .expect("cache");
        let ns = cache.derive_namespace("genie");

        cache
            .store(
                &ns,
                &conv_b,
                &make_pages(1_000, 64),
                Some(make_snap(base_depth)),
                100,
            )
            .expect("store B");
        cache.persist_to_cold(&ns, &conv_b, 100).expect("persist B");
        cache
            .store(
                &ns,
                &conv_a_t1,
                &make_pages(2_000, 64),
                Some(make_snap(base_depth)),
                200,
            )
            .expect("store A t1");
        cache
            .persist_to_cold(&ns, &conv_a_t1, 200)
            .expect("persist A t1");
        for _ in 0..400 {
            cache.poll_cold(200);
            if cache.cold_counters().persisted >= 2 {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(cache.cold_counters().persisted, 2);

        // Now conv_a grows to 3072 tokens: evicting conv_a's own older 2048 record
        // frees enough quota so 3072 supersedes 2048 cleanly WITHOUT evicting conv_b!
        cache
            .store(
                &ns,
                &conv_a_t2,
                &make_pages(2_000, 96),
                Some(make_snap(deeper_depth)),
                300,
            )
            .expect("store A t2");
        cache
            .persist_to_cold(&ns, &conv_a_t2, 300)
            .expect("persist A t2 supersedes same-namespace ancestor");
        for _ in 0..400 {
            cache.poll_cold(300);
            if cache.cold_counters().persisted >= 3 {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(
            cache.cold_counters().persisted,
            3,
            "deeper same-lineage record must supersede shallower ancestor instead of being dropped"
        );

        cache.evict_fraction(1.0).expect("clear hot cache");
        let restored_a = cache.match_with_cold(&ns, &conv_a_t2, 400);
        assert_eq!(restored_a.matched_tokens(), deeper_depth);
        let restored_b = cache.match_with_cold(&ns, &conv_b, 400);
        assert_eq!(
            restored_b.matched_tokens(),
            base_depth,
            "sibling Conversation B must survive same-namespace replacement"
        );

        cache.shutdown_cold();
        let _ = std::fs::remove_dir_all(&cold_dir);
    }

    #[test]
    fn poll_match_with_cold_fallback_is_nonblocking_and_honors_expired_deadline() {
        let cold_dir = std::env::temp_dir().join(format!(
            "engine-cold-nonblocking-poll-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&cold_dir);
        std::fs::create_dir_all(&cold_dir).expect("cold dir");

        let text = fixture();
        let depth = cache::cold::MIN_RESTORE_TOKENS;
        let layout = StateLayout::new(&text, 4_096, 32).expect("legal layout");
        let page_bytes = layout.page_bytes();
        let pages: Vec<PageRef> = (0..64)
            .map(|idx| Page::new(idx as u64, vec![(idx & 0xff) as u8; page_bytes]))
            .collect();
        let snap = cache::restore::Snapshot::complete(
            depth,
            CacheGatedDelta {
                convolution: vec![3u8; 3 * 1536],
                recurrent: vec![4u8; 3 * 2048],
            },
        );
        let tokens: Vec<u32> = (20_000..20_000 + depth as u32).collect();

        let config = PrefixCacheConfig {
            page_size: 32,
            gdn_chunk: 1,
            hot_bytes: 32 << 20,
            ttl_ms: 60_000,
            admission_total_bytes: 64 << 20,
            admission_session_bytes: 64 << 20,
            salt: "genie".to_string(),
            cold_dir: None,
            cold_disk_quota: None,
        };
        let cold = super::ColdCacheConfig {
            root: cold_dir.clone(),
            disk_quota: 32 << 20,
        };
        let mut cache = PrefixCache::new_with_cold(&config, &facts(), &text, 4_096, Some(&cold))
            .expect("cache");
        let ns = cache.derive_namespace("genie");
        cache
            .store(&ns, &tokens, &pages, Some(snap), 100)
            .expect("store");
        cache.persist_to_cold(&ns, &tokens, 100).expect("persist");
        for _ in 0..400 {
            cache.poll_cold(100);
            if cache.cold_counters().persisted >= 1 {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(cache.cold_counters().persisted, 1);
        cache.evict_fraction(1.0).expect("clear hot");

        // Negative control: an already-expired deadline returns Ready(Hot(miss))
        // immediately without blocking or issuing an adopt.
        let expired = std::time::Instant::now()
            .checked_sub(Duration::from_secs(1))
            .unwrap_or_else(std::time::Instant::now);
        let t0 = std::time::Instant::now();
        let expired_res = cache.poll_match_with_cold_fallback(&ns, &tokens, 200, Some(expired));
        assert!(t0.elapsed() < Duration::from_millis(50));
        match expired_res {
            super::ColdMatchPoll::Ready(m) => assert_eq!(m.matched_tokens(), 0),
            super::ColdMatchPoll::Pending { .. } => {
                panic!("expired deadline must not stay pending")
            }
        }

        // Non-blocking poll initiates background adopt and settles without blocking.
        let t_start = std::time::Instant::now();
        let first = cache.poll_match_with_cold_fallback(&ns, &tokens, 300, None);
        assert!(
            t_start.elapsed() < Duration::from_millis(50),
            "single poll_match_with_cold_fallback call must return immediately without sleeping"
        );
        let mut deadline = match first {
            super::ColdMatchPoll::Ready(found) => {
                assert_eq!(found.matched_tokens(), depth);
                cache.shutdown_cold();
                let _ = std::fs::remove_dir_all(&cold_dir);
                return;
            }
            super::ColdMatchPoll::Pending { deadline } => deadline,
        };
        let resolved = loop {
            match cache.poll_match_with_cold_fallback(&ns, &tokens, 300, Some(deadline)) {
                super::ColdMatchPoll::Ready(found) => break found,
                super::ColdMatchPoll::Pending { deadline: dl } => {
                    deadline = dl;
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
        };
        assert_eq!(resolved.matched_tokens(), depth);
        assert_eq!(resolved.snapshot_depth(), Some(depth));

        cache.shutdown_cold();
        let _ = std::fs::remove_dir_all(&cold_dir);
    }

    #[test]
    fn hot_resident_persist_protects_cold_only_victim_and_shallow_eviction_preserves_deeper_backup()
    {
        let cold_dir = std::env::temp_dir().join(format!(
            "engine-cold-spill-protect-e2e-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&cold_dir);
        std::fs::create_dir_all(&cold_dir).expect("cold dir");

        let text = fixture();
        let page_size = 32usize;
        let max_tokens = 4_096usize;
        let layout = StateLayout::new(&text, max_tokens, page_size).expect("legal layout");
        let page_bytes = layout.page_bytes();
        let snap_bytes = layout.snapshot_bytes();

        // Two distinct multi-turn sessions mirroring the 102K + 75K contention
        // under tight hot RAM (~1.3 sessions) and tight SSD quota (~1.2 sessions):
        // - Session 1 starts at 2048 (64p), grows to 3072 (96p), then 3328 (104p).
        // - Session 2 starts at 2048 (64p) and grows to 2560 (80p) before being
        //   evicted from hot RAM by Session 1.
        let s1_base_depth = cache::cold::MIN_RESTORE_TOKENS; // 2048 = 64p
        let s1_grow1_depth = 3_072usize; // 96p
        let s1_grow2_depth = 3_328usize; // 104p
        let s2_anc_depth = cache::cold::MIN_RESTORE_TOKENS; // 2048 = 64p
        let s2_deep_depth = 2_560usize; // 80p

        let s1_grow2: Vec<u32> = (10_000..10_000 + s1_grow2_depth as u32).collect();
        let s1_grow1 = s1_grow2[..s1_grow1_depth].to_vec();
        let s1_base = s1_grow2[..s1_base_depth].to_vec();

        let s2_deep: Vec<u32> = (60_000..60_000 + s2_deep_depth as u32).collect();
        let s2_anc = s2_deep[..s2_anc_depth].to_vec();

        let make_pages = |seed: u64, count: usize, fill: u8| -> Vec<PageRef> {
            (0..count)
                .map(|idx| {
                    Page::new(
                        seed + idx as u64,
                        vec![fill.wrapping_add(idx as u8); page_bytes],
                    )
                })
                .collect()
        };
        let make_snap = |d: usize, fill: u8| {
            cache::restore::Snapshot::complete(
                d,
                CacheGatedDelta {
                    convolution: vec![fill; 3 * 1536],
                    recurrent: vec![fill.wrapping_add(1); 3 * 2048],
                },
            )
        };

        // Hot budget holds Session 1 base (64p) + Session 2 deep (80p) = 144p + 3 snaps
        // cleanly (~1.35 sessions), but CANNOT hold Session 1 grow1 (96p) + Session 2
        // (80p) = 176p, nor Session 1 grow1 (96p) + Session 2 ancestor (64p) = 160p,
        // forcing Stage 4 eviction of BOTH `s2_deep` AND `s2_anc`!
        let hot_bytes = ((152 * page_bytes + 4 * snap_bytes) as u64).max(store_bytes(&layout));
        assert!(
            ((64 + 80) * page_bytes + 3 * snap_bytes) as u64 <= hot_bytes,
            "hot budget must hold initial Session 1 + Session 2"
        );
        assert!(
            ((96 + 64) * page_bytes) as u64 > hot_bytes,
            "hot budget must force full eviction of Session 2 (deep leaf + shallow ancestor)"
        );

        // Compute exact ColdTier disk demands and size SSD quota to ~1.2 sessions:
        // fits one full session (`s1_grow2` OR `s2_deep`), NOT both simultaneously.
        let ns_probe = facts().namespace(&layout, "genie");
        let s1_cold_ns =
            super::cold_record_namespace(&ns_probe, &s1_grow2, cache::cold::MIN_RESTORE_TOKENS);
        let s2_cold_ns =
            super::cold_record_namespace(&ns_probe, &s2_deep, cache::cold::MIN_RESTORE_TOKENS);
        let s1_grow2_demand = cache::cold::RestorePoint::disk_demand_of(
            &s1_cold_ns,
            s1_grow2_depth,
            &make_pages(1_000, s1_grow2_depth / page_size, 0x10),
            Some(&make_snap(s1_grow2_depth, 0x13)),
        );
        let s2_deep_demand = cache::cold::RestorePoint::disk_demand_of(
            &s2_cold_ns,
            s2_deep_depth,
            &make_pages(5_000, s2_deep_depth / page_size, 0x50),
            Some(&make_snap(s2_deep_depth, 0x52)),
        );
        let disk_quota = s1_grow2_demand + s2_deep_demand / 2;
        assert!(disk_quota > s1_grow2_demand && disk_quota > s2_deep_demand);
        assert!(
            s1_grow2_demand + s2_deep_demand > disk_quota,
            "SSD quota must NOT hold Session 1 (grow2) and Session 2 (deep) simultaneously"
        );

        let config = PrefixCacheConfig {
            page_size,
            gdn_chunk: 1,
            hot_bytes,
            ttl_ms: 60_000,
            admission_total_bytes: hot_bytes * 4,
            admission_session_bytes: hot_bytes * 4,
            salt: "genie".to_string(),
            cold_dir: None,
            cold_disk_quota: None,
        };
        let cold = super::ColdCacheConfig {
            root: cold_dir.clone(),
            disk_quota,
        };
        let mut cache =
            PrefixCache::new_with_cold(&config, &facts(), &text, max_tokens, Some(&cold))
                .expect("cache");
        let ns = cache.derive_namespace("genie");

        // 1. Prime Session 1 (2048) in hot RAM and persist its redundant copy to SSD.
        cache
            .store(
                &ns,
                &s1_base,
                &make_pages(1_000, s1_base_depth / page_size, 0x10),
                Some(make_snap(s1_base_depth, 0x11)),
                100,
            )
            .expect("store s1 base");
        cache
            .persist_to_cold(&ns, &s1_base, 100)
            .expect("persist s1 base");
        for _ in 0..400 {
            cache.poll_cold(100);
            if cache.cold_counters().persisted >= 1 {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(cache.cold_counters().persisted, 1);

        // 2. Prime Session 2 ancestor (2048) then deeper leaf (2560) in hot RAM.
        cache
            .store(
                &ns,
                &s2_anc,
                &make_pages(5_000, s2_anc_depth / page_size, 0x50),
                Some(make_snap(s2_anc_depth, 0x51)),
                200,
            )
            .expect("store s2 anc");
        cache
            .store(
                &ns,
                &s2_deep,
                &make_pages(5_000, s2_deep_depth / page_size, 0x50),
                Some(make_snap(s2_deep_depth, 0x52)),
                250,
            )
            .expect("store s2 deep");
        assert_eq!(cache.match_depth_hint(&ns, &s1_base), s1_base_depth);
        assert_eq!(cache.match_depth_hint(&ns, &s2_deep), s2_deep_depth);

        // 3. Session 1 grows to 3072 -> overflows `hot_bytes` and evicts Session 2
        //    (first `s2_deep` = 2560, which spills to SSD and evicts hot-redundant
        //    `s1_base`; then `s2_anc` = 2048, which MUST NOT clobber 2560 on SSD!).
        cache
            .store(
                &ns,
                &s1_grow1,
                &make_pages(1_000, s1_grow1_depth / page_size, 0x10),
                Some(make_snap(s1_grow1_depth, 0x12)),
                300,
            )
            .expect("store s1 grow1 evicting s2");
        for _ in 0..400 {
            cache.poll_cold(300);
            if cache.cold_counters().persisted >= 2 && cache.cold_reserved_bytes() == 0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(
            cache.match_depth_hint(&ns, &s2_deep),
            0,
            "Session 2 must be fully evicted from hot RAM"
        );
        assert_eq!(
            cache.match_depth_hint(&ns, &s1_grow1),
            s1_grow1_depth,
            "Session 1 must remain hot in RAM"
        );
        assert_eq!(
            cache.cold_counters().persisted,
            2,
            "only Session 2 deep leaf (2560) should spill; shallower 2048 ancestor must be skipped"
        );

        // 4. Session 1 (`hot_resident = true`, currently has NO record on SSD!) grows
        //    to 3328 and calls `persist_to_cold` -> MUST NOT evict cold-only Session 2!
        let evicted_before_s1_persist = cache.cold_counters().evicted;
        let persisted_before_s1_persist = cache.cold_counters().persisted;
        cache
            .store(
                &ns,
                &s1_grow2,
                &make_pages(1_000, s1_grow2_depth / page_size, 0x10),
                Some(make_snap(s1_grow2_depth, 0x13)),
                400,
            )
            .expect("store s1 grow2");
        cache
            .persist_to_cold(&ns, &s1_grow2, 400)
            .expect("hot-resident persist must skip cleanly when only cold-only records remain");
        for _ in 0..30 {
            cache.poll_cold(400);
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(
            cache.cold_counters().evicted,
            evicted_before_s1_persist,
            "hot-resident Session 1 persist must NOT evict cold-only Session 2 from SSD"
        );
        assert_eq!(
            cache.cold_counters().persisted,
            persisted_before_s1_persist,
            "hot-resident Session 1 must not write over cold-only Session 2 under tight quota"
        );

        // 5. Direct shallower spill of Session 2 ancestor (2048) must also be ignored
        //    so deeper 2560 backup on SSD is never clobbered.
        cache
            .persist_direct_to_cold(
                &ns,
                &s2_anc,
                &make_pages(5_000, s2_anc_depth / page_size, 0x50),
                Some(make_snap(s2_anc_depth, 0x51)),
                450,
            )
            .expect("shallower direct spill skipped by depth-monotonicity guard");
        for _ in 0..30 {
            cache.poll_cold(450);
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(cache.cold_counters().persisted, persisted_before_s1_persist);

        // 6. Pin Session 1 (3328) in hot RAM while Session 2 resumes (`s2_deep + 64`
        //    new tokens): `poll_match_with_cold_fallback` MUST adopt Session 2's full
        //    2560-token backup cleanly via `PrefixMatch::Cold` (zero cold miss) without
        //    evicting pinned Session 1!
        let matched_s1 = cache.match_prefix(&ns, &s1_grow2, 500);
        assert_eq!(matched_s1.matched_tokens(), s1_grow2_depth);
        let mut guard_s1 = cache.begin(&ns, &matched_s1);

        let mut s2_resume = s2_deep.clone();
        s2_resume.extend(90_000..90_064);
        let mut deadline = None;
        let resumed_s2 = loop {
            match cache.poll_match_with_cold_fallback(&ns, &s2_resume, 550, deadline) {
                super::ColdMatchPoll::Ready(found) => break found,
                super::ColdMatchPoll::Pending { deadline: dl } => {
                    deadline = Some(dl);
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
        };
        assert!(
            matches!(resumed_s2, super::PrefixMatch::Cold(_)),
            "while Session 1 is pinned and fills hot_bytes, Session 2 must adopt via PrefixMatch::Cold"
        );
        assert_eq!(resumed_s2.matched_tokens(), s2_deep_depth);
        assert_eq!(resumed_s2.snapshot_depth(), Some(s2_deep_depth));
        assert_eq!(
            cache.match_depth_hint(&ns, &s1_grow2),
            s1_grow2_depth,
            "pinned Session 1 must remain intact in hot RAM"
        );
        drop(resumed_s2);
        drop(matched_s1);
        guard_s1.settle(&mut cache).expect("settle s1 guard");

        // 7. After Session 1 unpins and hot cache clears, Session 2 promotes cleanly to Hot.
        cache.evict_fraction(1.0).expect("clear hot cache");
        let promoted_s2 = cache.match_with_cold(&ns, &s2_resume, 600);
        assert_eq!(promoted_s2.matched_tokens(), s2_deep_depth);
        assert_eq!(promoted_s2.snapshot_depth(), Some(s2_deep_depth));

        cache.shutdown_cold();
        let _ = std::fs::remove_dir_all(&cold_dir);
    }

    #[test]
    fn shared_trunk_sessions_diverging_beyond_tail_cap_are_protected_as_distinct_branches() {
        // Two concurrent sessions sharing a 16K-token repository prefix and
        // diverging by 3,072 tokens (> 2,048) share 84% > 75% of the shorter
        // sequence, yet are distinct sessions. Under hot-budget pressure, an
        // older unrelated primer must be evicted before Session 2's branch.
        let text = fixture();
        let page_size = 32usize;
        let max_tokens = 32_768usize;
        let layout = StateLayout::new(&text, max_tokens, page_size).expect("legal layout");
        let page_bytes = layout.page_bytes();
        let snap_bytes = layout.snapshot_bytes();

        let trunk_pages = 512usize; // 16,384 tokens
        let tail_pages = 96usize; // 3,072 divergent tokens (> 2,048)
        let primer_pages = 512usize; // 16,384 tokens (unrelated primer)
        let grow_pages = 64usize; // 2,048 tokens forcing eviction

        // Budget fits primer + trunk + s1 + s2 (512 + 512 + 96 + 96 = 1216p + 4 snaps),
        // but NOT + grow (1280p + 5 snaps), forcing eviction of the older primer.
        let hot_bytes = ((1240 * page_bytes + 5 * snap_bytes) as u64).max(store_bytes(&layout));
        let cfg = PrefixCacheConfig {
            page_size,
            gdn_chunk: 1,
            hot_bytes,
            ttl_ms: 60_000,
            admission_total_bytes: hot_bytes * 4,
            admission_session_bytes: hot_bytes * 4,
            salt: "shared-trunk-branches".into(),
            cold_dir: None,
            cold_disk_quota: None,
        };
        let mut cache = PrefixCache::new(&cfg, &facts(), &text, max_tokens).expect("open cache");
        cache.set_max_protected_branches(2);
        let ns = cache.derive_namespace("shared-trunk-branches");

        let make_pages = |seed: u64, count: usize, fill: u8| -> Vec<PageRef> {
            (0..count)
                .map(|idx| Page::new(seed + idx as u64, vec![fill; page_bytes]))
                .collect()
        };
        let make_snap = |d: usize, fill: u8| {
            cache::restore::Snapshot::complete(
                d,
                CacheGatedDelta {
                    convolution: vec![fill; 3 * 1536],
                    recurrent: vec![fill.wrapping_add(1); 3 * 2048],
                },
            )
        };

        // 1. Old unrelated primer stored at t=100 (oldest entry).
        let primer_tokens: Vec<u32> =
            (100_000..100_000 + (primer_pages * page_size) as u32).collect();
        cache
            .store(
                &ns,
                &primer_tokens,
                &make_pages(10_000, primer_pages, 1),
                Some(make_snap(primer_tokens.len(), 1)),
                100,
            )
            .expect("store primer");

        // 2. Shared 16K trunk + Session 2 (diverging by 3,072 tokens) at t=200.
        let trunk: Vec<u32> = (1..=trunk_pages * page_size).map(|x| x as u32).collect();
        let trunk_pages_ref = make_pages(20_000, trunk_pages, 2);
        let mut s2 = trunk.clone();
        s2.extend(200_000..200_000 + (tail_pages * page_size) as u32);
        let mut s2_pages_ref = trunk_pages_ref.clone();
        s2_pages_ref.extend(make_pages(30_000, tail_pages, 3));
        cache
            .store(&ns, &s2, &s2_pages_ref, Some(make_snap(s2.len(), 2)), 200)
            .expect("store s2");

        // 3. Session 1 sharing the same 16K trunk + diverging by 3,072 tokens at t=300.
        let mut s1 = trunk.clone();
        s1.extend(300_000..300_000 + (tail_pages * page_size) as u32);
        let mut s1_pages_ref = trunk_pages_ref.clone();
        s1_pages_ref.extend(make_pages(40_000, tail_pages, 4));
        cache
            .store(&ns, &s1, &s1_pages_ref, Some(make_snap(s1.len(), 3)), 300)
            .expect("store s1");

        // 4. Session 1 grows at t=400, exceeding hot_bytes -> MUST evict the older
        //    unrelated primer rather than Session 2's 3,072-token branch!
        let mut s1_grow = s1.clone();
        s1_grow.extend(400_000..400_000 + (grow_pages * page_size) as u32);
        let mut s1_grow_pages = s1_pages_ref.clone();
        s1_grow_pages.extend(make_pages(50_000, grow_pages, 5));
        cache
            .store(
                &ns,
                &s1_grow,
                &s1_grow_pages,
                Some(make_snap(s1_grow.len(), 4)),
                400,
            )
            .expect("store s1_grow");

        assert_eq!(
            cache.match_depth_hint(&ns, &s2),
            s2.len(),
            "Session 2 must stay resident in hot RAM while older unrelated primer is evicted"
        );
        assert_eq!(
            cache.match_depth_hint(&ns, &primer_tokens),
            0,
            "oldest unrelated primer must be evicted first"
        );
    }

    #[test]
    fn attach_checkpoint_reverse_order_under_hot_budget_preserves_deeper_checkpoints() {
        // Reproduces multi-turn Turn-1 checkpoint attachment in reverse depth order
        // (`4096` -> `3200` -> `2048` -> `1536` -> `768`) when hot RAM is full of
        // older conversations: attaching shallower checkpoints must evict older
        // unprotected leaves rather than stripping deeper checkpoints from the
        // brand-new Turn-1 leaf.
        let text = fixture();
        let page_size = 32usize;
        let max_tokens = 8_192usize;
        let layout = StateLayout::new(&text, max_tokens, page_size).expect("legal layout");
        let page_bytes = layout.page_bytes();
        let snap_bytes = layout.snapshot_bytes();

        let seq_pages = 128usize; // 4,096 tokens
        let one_leaf_bytes = (seq_pages * page_bytes + snap_bytes) as u64;
        // Budget fits 2 leaves + 4 intermediate snapshots (~2.5 leaves), so after
        // storing 2 stale leaves and 1 fresh leaf, reverse-order attach_checkpoint
        // triggers `reclaim_hot_headroom` on every intermediate snapshot.
        let hot_bytes = (one_leaf_bytes * 2 + (snap_bytes as u64) * 5).max(store_bytes(&layout));
        let cfg = PrefixCacheConfig {
            page_size,
            gdn_chunk: 1,
            hot_bytes,
            ttl_ms: 60_000,
            admission_total_bytes: hot_bytes * 4,
            admission_session_bytes: hot_bytes * 4,
            salt: "reverse-attach-ckpt".into(),
            cold_dir: None,
            cold_disk_quota: None,
        };
        let mut cache = PrefixCache::new(&cfg, &facts(), &text, max_tokens).expect("open cache");
        cache.set_max_protected_branches(1);
        let ns = cache.derive_namespace("reverse-attach-ckpt");

        let make_pages = |seed: u64, fill: u8| -> Vec<PageRef> {
            (0..seq_pages)
                .map(|idx| Page::new(seed + idx as u64, vec![fill; page_bytes]))
                .collect()
        };
        let make_snap = |d: usize, fill: u8| {
            cache::restore::Snapshot::complete(
                d,
                CacheGatedDelta {
                    convolution: vec![fill; 3 * 1536],
                    recurrent: vec![fill.wrapping_add(1); 3 * 2048],
                },
            )
        };

        // Fill hot budget with 2 older conversations.
        let old1: Vec<u32> = (10_000..10_000 + (seq_pages * page_size) as u32).collect();
        cache
            .store(
                &ns,
                &old1,
                &make_pages(1_000, 1),
                Some(make_snap(old1.len(), 1)),
                100,
            )
            .expect("store old1");
        let old2: Vec<u32> = (20_000..20_000 + (seq_pages * page_size) as u32).collect();
        cache
            .store(
                &ns,
                &old2,
                &make_pages(2_000, 2),
                Some(make_snap(old2.len(), 2)),
                200,
            )
            .expect("store old2");

        // Store fresh Turn-1 leaf at 4096 tokens, then attach intermediate
        // checkpoints in descending depth order just like resident.rs.
        let fresh: Vec<u32> = (30_000..30_000 + (seq_pages * page_size) as u32).collect();
        cache
            .store(
                &ns,
                &fresh,
                &make_pages(3_000, 3),
                Some(make_snap(fresh.len(), 3)),
                300,
            )
            .expect("store fresh leaf");
        for (i, &depth) in [3200usize, 2048, 1536, 768].iter().enumerate() {
            assert!(
                cache
                    .attach_checkpoint(&ns, &fresh[..depth], make_snap(depth, (10 + i) as u8), 300)
                    .expect("attach intermediate checkpoint"),
                "checkpoint at depth {depth} must attach cleanly"
            );
        }

        // Turn-2 at 80% similarity (diverges after 3296 tokens) MUST restore from 3200,
        // NOT fall back to 768.
        let mut turn2_80 = fresh[..3296].to_vec();
        turn2_80.extend(90_000..90_800);
        let m80 = cache.match_prefix(&ns, &turn2_80, 400);
        assert_eq!(m80.matched_tokens(), 3296);
        assert_eq!(
            m80.snapshot_depth(),
            Some(3200),
            "reverse-order attach_checkpoint must not strip deeper checkpoint 3200"
        );

        let mut turn2_50 = fresh[..2080].to_vec();
        turn2_50.extend(95_000..97_000);
        let m50 = cache.match_prefix(&ns, &turn2_50, 400);
        assert_eq!(m50.matched_tokens(), 2080);
        assert_eq!(
            m50.snapshot_depth(),
            Some(2048),
            "reverse-order attach_checkpoint must not strip intermediate checkpoint 2048"
        );
    }

    #[test]
    fn shutdown_cold_spills_unpersisted_hot_leaf_to_ssd() {
        let cold_dir = std::env::temp_dir().join(format!(
            "engine-cold-shutdown-spill-leaf-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&cold_dir);
        std::fs::create_dir_all(&cold_dir).expect("cold dir");

        let text = fixture();
        let layout = StateLayout::new(&text, 4_096, 32).expect("legal layout");
        let page_bytes = layout.page_bytes();
        let make_pages = |seed: u64, count: usize| -> Vec<PageRef> {
            (0..count)
                .map(|idx| Page::new(seed + idx as u64, vec![(idx & 0xff) as u8; page_bytes]))
                .collect()
        };
        let make_snap = |d: usize| {
            cache::restore::Snapshot::complete(
                d,
                CacheGatedDelta {
                    convolution: vec![1u8; 3 * 1536],
                    recurrent: vec![2u8; 3 * 2048],
                },
            )
        };

        let base_depth = cache::cold::MIN_RESTORE_TOKENS; // 2048 tokens
        let turn2_depth = base_depth + 256;
        let conv_t1: Vec<u32> = (10_000..10_000 + base_depth as u32).collect();
        let mut conv_t2 = conv_t1.clone();
        conv_t2.extend(80_000..80_256);

        let config = PrefixCacheConfig {
            page_size: 32,
            gdn_chunk: 1,
            hot_bytes: 32 << 20,
            ttl_ms: 60_000,
            admission_total_bytes: 64 << 20,
            admission_session_bytes: 64 << 20,
            salt: "genie".to_string(),
            cold_dir: None,
            cold_disk_quota: None,
        };
        let cold = super::ColdCacheConfig {
            root: cold_dir.clone(),
            disk_quota: 64 << 20,
        };

        {
            let mut cache =
                PrefixCache::new_with_cold(&config, &facts(), &text, 4_096, Some(&cold))
                    .expect("open cache 1");
            let ns = cache.derive_namespace("genie");
            cache
                .store(
                    &ns,
                    &conv_t1,
                    &make_pages(1_000, base_depth / 32),
                    Some(make_snap(base_depth)),
                    100,
                )
                .expect("store turn 1");
            cache
                .persist_to_cold(&ns, &conv_t1, 100)
                .expect("persist turn 1");
            // Store turn 2 in hot RAM ONLY (do not call persist_to_cold).
            cache
                .store(
                    &ns,
                    &conv_t2,
                    &make_pages(2_000, turn2_depth / 32),
                    Some(make_snap(turn2_depth)),
                    200,
                )
                .expect("store turn 2");
            cache.shutdown_cold();
        }

        // Reopen with empty hot RAM -> turn 2 must be restored from SSD cold tier!
        {
            let mut reopened =
                PrefixCache::new_with_cold(&config, &facts(), &text, 4_096, Some(&cold))
                    .expect("open cache 2");
            let ns = reopened.derive_namespace("genie");
            let restored = reopened.match_with_cold(&ns, &conv_t2, 300);
            assert_eq!(
                restored.matched_tokens(),
                turn2_depth,
                "shutdown_cold must spill unpersisted hot leaf to SSD"
            );
            reopened.shutdown_cold();
        }
        let _ = std::fs::remove_dir_all(&cold_dir);
    }
}
