#![forbid(unsafe_code)]

//! Versioned prefix-cache checkpoint and SSD `ColdTier` binary codec for
//! `clover_moe` (`CloverMoeModelLM`).
//!
//! Safety invariants enforced across all entry points:
//! 1. Every capture helper calls [`CloverModel::flush_pending_commit`] first so
//!    `conv_state` and `ssm_state` reflect all committed tokens at
//!    `session.committed_len()`.
//! 2. Uncommitted draft tail pages are never captured or persisted:
//!    [`capture_physical_page`] rejects any page whose end exceeds
//!    `session.committed_len()`, and [`capture_snapshot`] captures strictly
//!    `0 .. session.committed_len().div_ceil(page_size)`.
//! 3. Response-only [`crate::penalty::CloverPenaltyState`] is never persisted
//!    inside shared prefix checkpoints.
//! 4. Decoding validates magic, version, flags, `layout_digest`, `KvFormat`,
//!    `CloverCachedStateFormat`, page/layer counts, exact byte length, and
//!    trailing SHA-256 checksum (fail-closed).

use std::fmt;
use std::mem::size_of;
use std::sync::Arc;

use metal::kv_pool::{KvFormat, KvPoolLayout, PhysicalPage};
use metal::nn::state_codec::{
    encode_state_codec_dequantize_i8_b32, encode_state_codec_quantize_i8_b32,
    state_codec_i8_b32_layer_bytes, StateCodecShape, STATE_CODEC_BLOCK,
};
use metal::nn::GpuError;
use sha2::{Digest, Sha256};

use crate::config::{CloverLayerType, CloverMoeConfig};
use crate::model::{CloverModel, CloverModelError, CloverSession};

/// Binary magic header for serialized [`CloverSessionSnapshot`] blobs.
pub const CLOVER_SNAPSHOT_MAGIC: [u8; 4] = *b"CLCK";

/// Wire format version for [`CloverSessionSnapshot`].
pub const CLOVER_SNAPSHOT_VERSION: u32 = 1;

/// Domain tag framing [`CloverStateLayout::namespace_digest`].
const CLOVER_NAMESPACE_DOMAIN: &str = "genie.clover-prefix-ns/1";

/// Fixed binary header size (`68` bytes).
const SNAPSHOT_HEADER_BYTES: usize = 4 + 4 + 4 + 8 + 4 + 1 + 1 + 2 + 32 + 4 + 4;

/// Trailing SHA-256 footer size (`32` bytes).
const SNAPSHOT_FOOTER_BYTES: usize = 32;

/// Errors returned by prefix-cache layout, capture, restore, and wire-codec operations.
#[derive(Debug)]
pub enum CloverPrefixError {
    ZeroPageSize,
    NoGatedDeltaLayer,
    UnsupportedCachedStateFormat {
        elements: usize,
    },
    UncommittedPage {
        page_index: usize,
        page_size: usize,
        committed_len: usize,
    },
    PageIndexOutOfRange {
        page_index: usize,
        pages: usize,
    },
    PageLengthMismatch {
        page_index: usize,
        expected: usize,
        actual: usize,
    },
    SnapshotShapeMismatch {
        part: &'static str,
        expected: usize,
        actual: usize,
    },
    InvalidFormat(String),
    CorruptSnapshot(String),
    LayoutMismatch {
        expected: [u8; 32],
        actual: [u8; 32],
    },
    Model(CloverModelError),
    Gpu(GpuError),
}

impl fmt::Display for CloverPrefixError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroPageSize => f.write_str("prefix cache page_size must be >= 1"),
            Self::NoGatedDeltaLayer => f.write_str("model has no gated-delta layers"),
            Self::UnsupportedCachedStateFormat { elements } => write!(
                f,
                "Int8B32 cached GDN state format requires elements ({elements}) divisible by {STATE_CODEC_BLOCK}"
            ),
            Self::UncommittedPage {
                page_index,
                page_size,
                committed_len,
            } => write!(
                f,
                "cannot capture uncommitted page {page_index} (covers up to {} > committed_len {committed_len})",
                (page_index + 1) * page_size
            ),
            Self::PageIndexOutOfRange { page_index, pages } => {
                write!(f, "page_index {page_index} out of range for {pages} pages")
            }
            Self::PageLengthMismatch {
                page_index,
                expected,
                actual,
            } => write!(
                f,
                "page {page_index} payload length mismatch: expected {expected} bytes, got {actual}"
            ),
            Self::SnapshotShapeMismatch {
                part,
                expected,
                actual,
            } => write!(
                f,
                "snapshot {part} byte length mismatch: expected {expected}, got {actual}"
            ),
            Self::InvalidFormat(msg) => write!(f, "invalid clover snapshot format: {msg}"),
            Self::CorruptSnapshot(msg) => write!(f, "corrupt clover snapshot: {msg}"),
            Self::LayoutMismatch { .. } => {
                f.write_str("snapshot layout_digest does not match target CloverStateLayout")
            }
            Self::Model(err) => write!(f, "{err}"),
            Self::Gpu(err) => write!(f, "Metal GPU error: {err}"),
        }
    }
}

impl std::error::Error for CloverPrefixError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Model(err) => Some(err),
            Self::Gpu(err) => Some(err),
            _ => None,
        }
    }
}

impl From<CloverModelError> for CloverPrefixError {
    fn from(err: CloverModelError) -> Self {
        Self::Model(err)
    }
}

impl From<GpuError> for CloverPrefixError {
    fn from(err: GpuError) -> Self {
        Self::Gpu(err)
    }
}

/// Dormant storage format for GDN recurrent `ssm_state` snapshots.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum CloverCachedStateFormat {
    /// Exact FP32 `[value_heads, value_dim, key_dim]` state (default for lossless restore).
    #[default]
    ExactF32 = 0,
    /// Block-32 symmetric INT8 + BF16 scale via `metal::nn::state_codec`.
    Int8B32 = 1,
}

impl CloverCachedStateFormat {
    /// Canonical lowercase identity tag.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ExactF32 => "f32",
            Self::Int8B32 => "i8b32",
        }
    }

    fn from_tag(tag: u8) -> Result<Self, CloverPrefixError> {
        match tag {
            0 => Ok(Self::ExactF32),
            1 => Ok(Self::Int8B32),
            other => Err(CloverPrefixError::InvalidFormat(format!(
                "unknown ssm_format tag {other}"
            ))),
        }
    }
}

fn kv_format_to_tag(fmt: KvFormat) -> u8 {
    match fmt {
        KvFormat::Fp32 => 0,
        KvFormat::Bf16 => 1,
        KvFormat::Int8 => 2,
        KvFormat::HqK4V3 => 3,
    }
}

fn kv_format_from_tag(tag: u8) -> Result<KvFormat, CloverPrefixError> {
    match tag {
        0 => Ok(KvFormat::Fp32),
        1 => Ok(KvFormat::Bf16),
        2 => Ok(KvFormat::Int8),
        3 => Ok(KvFormat::HqK4V3),
        other => Err(CloverPrefixError::InvalidFormat(format!(
            "unknown kv_format tag {other}"
        ))),
    }
}

/// Canonical byte layout descriptor for Clover KV pages and GDN state checkpoints.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CloverStateLayout {
    attention_layers: Vec<usize>,
    delta_layers: Vec<usize>,
    kv_format: KvFormat,
    cached_state_format: CloverCachedStateFormat,
    kv_heads: usize,
    head_dim: usize,
    page_size: usize,
    page_bytes: usize,
    conv_layer_bytes: usize,
    ssm_elements_per_layer: usize,
    ssm_layer_bytes: usize,
    max_context: usize,
    layer_kinds: String,
}

impl CloverStateLayout {
    /// Derive a validated [`CloverStateLayout`] from `config` and cache formats.
    pub fn new(
        config: &CloverMoeConfig,
        max_context: usize,
        page_size: usize,
        kv_format: KvFormat,
        cached_state_format: CloverCachedStateFormat,
    ) -> Result<Self, CloverPrefixError> {
        if page_size == 0 {
            return Err(CloverPrefixError::ZeroPageSize);
        }

        let mut attention_layers = Vec::new();
        let mut delta_layers = Vec::new();
        let mut layer_kinds = String::with_capacity(config.num_hidden_layers);
        for (idx, lt) in config.layer_types.iter().enumerate() {
            match lt {
                CloverLayerType::LinearAttention => {
                    delta_layers.push(idx);
                    layer_kinds.push('d');
                }
                CloverLayerType::FullAttention => {
                    attention_layers.push(idx);
                    layer_kinds.push('a');
                }
            }
        }

        let page_bytes = KvPoolLayout::new(
            kv_format,
            attention_layers.len(),
            page_size,
            config.num_key_value_heads,
            config.head_dim,
        )?
        .slot_bytes();

        let conv_layer_bytes =
            (config.linear_conv_kernel_dim - 1) * config.gdn_conv_dim() * size_of::<f32>();
        let ssm_elements_per_layer = config.linear_num_value_heads
            * config.linear_value_head_dim
            * config.linear_key_head_dim;
        let ssm_layer_bytes = match cached_state_format {
            CloverCachedStateFormat::ExactF32 => ssm_elements_per_layer * size_of::<f32>(),
            CloverCachedStateFormat::Int8B32 => {
                if !ssm_elements_per_layer.is_multiple_of(STATE_CODEC_BLOCK) {
                    return Err(CloverPrefixError::UnsupportedCachedStateFormat {
                        elements: ssm_elements_per_layer,
                    });
                }
                state_codec_i8_b32_layer_bytes(ssm_elements_per_layer)
            }
        };

        Ok(Self {
            attention_layers,
            delta_layers,
            kv_format,
            cached_state_format,
            kv_heads: config.num_key_value_heads,
            head_dim: config.head_dim,
            page_size,
            page_bytes,
            conv_layer_bytes,
            ssm_elements_per_layer,
            ssm_layer_bytes,
            max_context: max_context.min(config.max_position_embeddings),
            layer_kinds,
        })
    }

    /// Canonical versioned layout identity string.
    pub fn identity(&self) -> String {
        format!(
            "genie.clover-layout/1 kv={} page={} page_bytes={} kv_heads={} head_dim={} conv={} ssm={} ssm_fmt={} delta={} attn={} layers={}",
            self.kv_format.as_str(),
            self.page_size,
            self.page_bytes,
            self.kv_heads,
            self.head_dim,
            self.conv_layer_bytes,
            self.ssm_layer_bytes,
            self.cached_state_format.as_str(),
            self.delta_layers.len(),
            self.attention_layers.len(),
            self.layer_kinds,
        )
    }

    /// SHA-256 digest of [`Self::identity`], embedded in every serialized snapshot header.
    pub fn layout_digest(&self) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update(self.identity().as_bytes());
        let out = hasher.finalize();
        let mut digest = [0u8; 32];
        digest.copy_from_slice(&out);
        digest
    }

    /// Deterministic `NamespaceDigest` scoping SSD `ColdTier` records across
    /// `(model_id, weight_identity, layout.identity(), salt)`.
    pub fn namespace_digest(&self, model_id: &str, weight_identity: &str, salt: &str) -> [u8; 32] {
        let layout_id = self.identity();
        let mut hasher = Sha256::new();
        for part in [
            CLOVER_NAMESPACE_DOMAIN,
            model_id,
            weight_identity,
            layout_id.as_str(),
            salt,
        ] {
            hasher.update((part.len() as u64).to_le_bytes());
            hasher.update(part.as_bytes());
        }
        let out = hasher.finalize();
        let mut digest = [0u8; 32];
        digest.copy_from_slice(&out);
        digest
    }

    /// Byte size of one physical KV page across all full-attention layers.
    pub const fn page_bytes(&self) -> usize {
        self.page_bytes
    }

    /// Tokens per KV page.
    pub const fn page_size(&self) -> usize {
        self.page_size
    }

    /// Maximum sequence length covered by this layout.
    pub const fn max_context(&self) -> usize {
        self.max_context
    }

    /// KV storage format.
    pub const fn kv_format(&self) -> KvFormat {
        self.kv_format
    }

    /// Dormant GDN recurrent state format.
    pub const fn cached_state_format(&self) -> CloverCachedStateFormat {
        self.cached_state_format
    }

    /// Ascending full-attention layer indices.
    pub fn attention_layers(&self) -> &[usize] {
        &self.attention_layers
    }

    /// Ascending BD-GDN linear-attention layer indices.
    pub fn delta_layers(&self) -> &[usize] {
        &self.delta_layers
    }

    /// Byte size of one GDN layer's FP32 convolution history.
    pub const fn conv_layer_bytes(&self) -> usize {
        self.conv_layer_bytes
    }

    /// Total convolution bytes across all GDN layers.
    pub fn total_conv_bytes(&self) -> usize {
        self.delta_layers.len() * self.conv_layer_bytes
    }

    /// Byte size of one GDN layer's dormant recurrent state.
    pub const fn ssm_layer_bytes(&self) -> usize {
        self.ssm_layer_bytes
    }

    /// Total dormant recurrent state bytes across all GDN layers.
    pub fn total_ssm_bytes(&self) -> usize {
        self.delta_layers.len() * self.ssm_layer_bytes
    }

    /// Total serialized byte length of a [`CloverSessionSnapshot`] at `seq_len` committed tokens.
    pub fn snapshot_bytes(&self, seq_len: usize) -> usize {
        let num_pages = seq_len.div_ceil(self.page_size);
        SNAPSHOT_HEADER_BYTES
            + num_pages * self.page_bytes
            + self.total_conv_bytes()
            + self.total_ssm_bytes()
            + SNAPSHOT_FOOTER_BYTES
    }
}

/// Captured GDN convolution + recurrent state snapshot across all linear-attention layers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CloverGdnSnapshot {
    pub format: CloverCachedStateFormat,
    /// Flushed FP32 `[3, conv_dim]` per GDN layer in ascending layer order.
    pub conv_states: Vec<u8>,
    /// Flushed FP32 or `Int8B32` `[vh, vd, kd]` per GDN layer in ascending layer order.
    pub ssm_states: Vec<u8>,
}

/// Complete serializable session checkpoint (committed KV pages + flushed GDN states).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CloverSessionSnapshot {
    seq_len: usize,
    page_size: usize,
    kv_format: KvFormat,
    layout_digest: [u8; 32],
    /// Raw `KvPoolLayout` bytes for pages `0..seq_len.div_ceil(page_size)`.
    kv_pages: Vec<u8>,
    gdn: CloverGdnSnapshot,
}

impl CloverSessionSnapshot {
    /// Committed token count represented by this snapshot.
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Serialized wire byte length of this snapshot.
    pub fn byte_len(&self) -> usize {
        SNAPSHOT_HEADER_BYTES
            + self.kv_pages.len()
            + self.gdn.conv_states.len()
            + self.gdn.ssm_states.len()
            + SNAPSHOT_FOOTER_BYTES
    }

    /// Borrow the GDN state portion of this snapshot.
    pub const fn gdn(&self) -> &CloverGdnSnapshot {
        &self.gdn
    }

    /// Borrow the concatenated raw KV page payload bytes.
    pub fn kv_pages_bytes(&self) -> &[u8] {
        &self.kv_pages
    }

    /// Serialize this snapshot into the versioned `CLCK` v1 binary wire format
    /// with a trailing SHA-256 integrity checksum.
    pub fn to_bytes(&self, layout: &CloverStateLayout) -> Result<Vec<u8>, CloverPrefixError> {
        let expected_digest = layout.layout_digest();
        if self.layout_digest != expected_digest {
            return Err(CloverPrefixError::LayoutMismatch {
                expected: expected_digest,
                actual: self.layout_digest,
            });
        }
        let num_kv_pages = self.seq_len.div_ceil(layout.page_size);
        let expected_kv_bytes = num_kv_pages * layout.page_bytes;
        if self.kv_pages.len() != expected_kv_bytes {
            return Err(CloverPrefixError::SnapshotShapeMismatch {
                part: "kv_pages",
                expected: expected_kv_bytes,
                actual: self.kv_pages.len(),
            });
        }
        if self.gdn.conv_states.len() != layout.total_conv_bytes() {
            return Err(CloverPrefixError::SnapshotShapeMismatch {
                part: "conv_states",
                expected: layout.total_conv_bytes(),
                actual: self.gdn.conv_states.len(),
            });
        }
        if self.gdn.ssm_states.len() != layout.total_ssm_bytes() {
            return Err(CloverPrefixError::SnapshotShapeMismatch {
                part: "ssm_states",
                expected: layout.total_ssm_bytes(),
                actual: self.gdn.ssm_states.len(),
            });
        }

        let mut out = Vec::with_capacity(self.byte_len());
        out.extend_from_slice(&CLOVER_SNAPSHOT_MAGIC);
        out.extend_from_slice(&CLOVER_SNAPSHOT_VERSION.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // flags
        out.extend_from_slice(&(self.seq_len as u64).to_le_bytes());
        out.extend_from_slice(&(self.page_size as u32).to_le_bytes());
        out.push(kv_format_to_tag(self.kv_format));
        out.push(self.gdn.format as u8);
        out.extend_from_slice(&[0u8, 0u8]); // reserved
        out.extend_from_slice(&self.layout_digest);
        out.extend_from_slice(&(num_kv_pages as u32).to_le_bytes());
        out.extend_from_slice(&(layout.delta_layers.len() as u32).to_le_bytes());
        debug_assert_eq!(out.len(), SNAPSHOT_HEADER_BYTES);

        out.extend_from_slice(&self.kv_pages);
        out.extend_from_slice(&self.gdn.conv_states);
        out.extend_from_slice(&self.gdn.ssm_states);

        let digest = Sha256::digest(&out);
        out.extend_from_slice(&digest);
        Ok(out)
    }

    /// Decode and strictly validate a serialized `CLCK` v1 snapshot against `layout`.
    pub fn from_bytes(bytes: &[u8], layout: &CloverStateLayout) -> Result<Self, CloverPrefixError> {
        if bytes.len() < SNAPSHOT_HEADER_BYTES + SNAPSHOT_FOOTER_BYTES {
            return Err(CloverPrefixError::CorruptSnapshot(format!(
                "buffer too short: {} bytes < minimum {}",
                bytes.len(),
                SNAPSHOT_HEADER_BYTES + SNAPSHOT_FOOTER_BYTES
            )));
        }

        // Verify SHA-256 footer over all preceding header + payload bytes first.
        let body_len = bytes.len() - SNAPSHOT_FOOTER_BYTES;
        let expected_sha = Sha256::digest(&bytes[..body_len]);
        if expected_sha.as_slice() != &bytes[body_len..] {
            return Err(CloverPrefixError::CorruptSnapshot(
                "payload SHA-256 checksum mismatch".to_owned(),
            ));
        }

        if bytes[0..4] != CLOVER_SNAPSHOT_MAGIC {
            return Err(CloverPrefixError::InvalidFormat(format!(
                "bad snapshot magic {:?}",
                &bytes[0..4]
            )));
        }
        let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        if version != CLOVER_SNAPSHOT_VERSION {
            return Err(CloverPrefixError::InvalidFormat(format!(
                "unsupported snapshot version {version}, expected {CLOVER_SNAPSHOT_VERSION}"
            )));
        }
        let flags = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        if flags != 0 {
            return Err(CloverPrefixError::InvalidFormat(format!(
                "non-zero reserved flags {flags:#x} rejected in v{CLOVER_SNAPSHOT_VERSION}"
            )));
        }
        let seq_len_u64 = u64::from_le_bytes([
            bytes[12], bytes[13], bytes[14], bytes[15], bytes[16], bytes[17], bytes[18], bytes[19],
        ]);
        let seq_len = usize::try_from(seq_len_u64).map_err(|_| {
            CloverPrefixError::CorruptSnapshot("seq_len overflows usize".to_owned())
        })?;
        if seq_len > layout.max_context {
            return Err(CloverPrefixError::CorruptSnapshot(format!(
                "seq_len {seq_len} exceeds layout max_context {}",
                layout.max_context
            )));
        }
        let page_size = u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]) as usize;
        if page_size != layout.page_size {
            return Err(CloverPrefixError::InvalidFormat(format!(
                "page_size {page_size} does not match layout page_size {}",
                layout.page_size
            )));
        }
        let kv_format = kv_format_from_tag(bytes[24])?;
        if kv_format != layout.kv_format {
            return Err(CloverPrefixError::InvalidFormat(format!(
                "kv_format {:?} does not match layout {:?}",
                kv_format, layout.kv_format
            )));
        }
        let ssm_format = CloverCachedStateFormat::from_tag(bytes[25])?;
        if ssm_format != layout.cached_state_format {
            return Err(CloverPrefixError::InvalidFormat(format!(
                "ssm_format {:?} does not match layout {:?}",
                ssm_format, layout.cached_state_format
            )));
        }
        if bytes[26] != 0 || bytes[27] != 0 {
            return Err(CloverPrefixError::InvalidFormat(
                "non-zero reserved header bytes rejected".to_owned(),
            ));
        }

        let mut layout_digest = [0u8; 32];
        layout_digest.copy_from_slice(&bytes[28..60]);
        let expected_digest = layout.layout_digest();
        if layout_digest != expected_digest {
            return Err(CloverPrefixError::LayoutMismatch {
                expected: expected_digest,
                actual: layout_digest,
            });
        }

        let num_kv_pages =
            u32::from_le_bytes([bytes[60], bytes[61], bytes[62], bytes[63]]) as usize;
        let expected_pages = seq_len.div_ceil(layout.page_size);
        if num_kv_pages != expected_pages {
            return Err(CloverPrefixError::CorruptSnapshot(format!(
                "num_kv_pages {num_kv_pages} != expected {expected_pages} for seq_len {seq_len}"
            )));
        }
        let num_gdn_layers =
            u32::from_le_bytes([bytes[64], bytes[65], bytes[66], bytes[67]]) as usize;
        if num_gdn_layers != layout.delta_layers.len() {
            return Err(CloverPrefixError::CorruptSnapshot(format!(
                "num_gdn_layers {num_gdn_layers} != layout delta_layers {}",
                layout.delta_layers.len()
            )));
        }

        let kv_bytes = num_kv_pages
            .checked_mul(layout.page_bytes)
            .ok_or_else(|| CloverPrefixError::CorruptSnapshot("kv_pages byte overflow".into()))?;
        let conv_bytes = layout.total_conv_bytes();
        let ssm_bytes = layout.total_ssm_bytes();
        let expected_total = SNAPSHOT_HEADER_BYTES
            .checked_add(kv_bytes)
            .and_then(|v| v.checked_add(conv_bytes))
            .and_then(|v| v.checked_add(ssm_bytes))
            .and_then(|v| v.checked_add(SNAPSHOT_FOOTER_BYTES))
            .ok_or_else(|| CloverPrefixError::CorruptSnapshot("snapshot size overflow".into()))?;
        if bytes.len() != expected_total {
            return Err(CloverPrefixError::CorruptSnapshot(format!(
                "snapshot length {} != expected {expected_total}",
                bytes.len()
            )));
        }

        let mut cursor = SNAPSHOT_HEADER_BYTES;
        let kv_pages = bytes[cursor..cursor + kv_bytes].to_vec();
        cursor += kv_bytes;
        let conv_states = bytes[cursor..cursor + conv_bytes].to_vec();
        cursor += conv_bytes;
        let ssm_states = bytes[cursor..cursor + ssm_bytes].to_vec();
        cursor += ssm_bytes;
        debug_assert_eq!(cursor + SNAPSHOT_FOOTER_BYTES, bytes.len());

        Ok(Self {
            seq_len,
            page_size,
            kv_format,
            layout_digest,
            kv_pages,
            gdn: CloverGdnSnapshot {
                format: ssm_format,
                conv_states,
                ssm_states,
            },
        })
    }
}

// ---------------------------------------------------------------------------
// Zero-copy RadixCache & ColdTier helpers
// ---------------------------------------------------------------------------

/// Capture a zero-copy `Arc<PhysicalPage>` handle for one **fully committed** KV page.
///
/// Rejects any page whose end `(page_index + 1) * page_size` exceeds
/// `session.committed_len()` so uncommitted draft/partial tail pages can never
/// enter a shared `RadixCache`.
pub fn capture_physical_page(
    session: &CloverSession,
    layout: &CloverStateLayout,
    page_index: usize,
) -> Result<Arc<PhysicalPage>, CloverPrefixError> {
    if session.kv_pool().layout().page_size != layout.page_size
        || session.kv_pool().layout().format != layout.kv_format
    {
        return Err(CloverPrefixError::InvalidFormat(
            "session KvPagePool does not match CloverStateLayout".to_owned(),
        ));
    }
    let page_end = (page_index + 1)
        .checked_mul(layout.page_size)
        .ok_or_else(|| CloverPrefixError::PageIndexOutOfRange {
            page_index,
            pages: session.pages().len(),
        })?;
    if page_end > session.committed_len() {
        return Err(CloverPrefixError::UncommittedPage {
            page_index,
            page_size: layout.page_size,
            committed_len: session.committed_len(),
        });
    }
    let page = session
        .pages()
        .get(page_index)
        .ok_or(CloverPrefixError::PageIndexOutOfRange {
            page_index,
            pages: session.pages().len(),
        })?;
    Ok(Arc::clone(page))
}

/// Attach a prefix of shared physical KV pages to `session` at `committed_len`.
pub fn attach_physical_pages(
    session: &mut CloverSession,
    layout: &CloverStateLayout,
    pages: &[Arc<PhysicalPage>],
    committed_len: usize,
) -> Result<(), CloverPrefixError> {
    if session.kv_pool().layout().page_size != layout.page_size
        || session.kv_pool().layout().format != layout.kv_format
    {
        return Err(CloverPrefixError::InvalidFormat(
            "session KvPagePool does not match CloverStateLayout".to_owned(),
        ));
    }
    let expected_pages = committed_len.div_ceil(layout.page_size);
    if pages.len() != expected_pages {
        return Err(CloverPrefixError::PageIndexOutOfRange {
            page_index: pages.len(),
            pages: expected_pages,
        });
    }
    session.attach_pages_raw(pages.to_vec(), committed_len)?;
    Ok(())
}

/// Allocate a fresh physical KV page, write `payload` into it, and bind it at `page_index`.
pub fn restore_page(
    session: &mut CloverSession,
    layout: &CloverStateLayout,
    page_index: usize,
    payload: &[u8],
) -> Result<Arc<PhysicalPage>, CloverPrefixError> {
    if payload.len() != layout.page_bytes {
        return Err(CloverPrefixError::PageLengthMismatch {
            page_index,
            expected: layout.page_bytes,
            actual: payload.len(),
        });
    }
    let page = Arc::new(session.kv_pool().allocate()?);
    page.write_bytes(payload)?;
    session.set_page_at(page_index, Arc::clone(&page))?;
    Ok(page)
}

/// Flush pending deferred commits on `session` and capture all GDN `conv_state`
/// and `ssm_state` tensors according to `layout.cached_state_format()`.
pub fn capture_gdn_state(
    model: &CloverModel,
    session: &mut CloverSession,
    layout: &CloverStateLayout,
) -> Result<CloverGdnSnapshot, CloverPrefixError> {
    if layout.delta_layers.is_empty() {
        return Err(CloverPrefixError::NoGatedDeltaLayer);
    }
    if session.gdn_layer_count() != layout.delta_layers.len() {
        return Err(CloverPrefixError::SnapshotShapeMismatch {
            part: "gdn_layers",
            expected: layout.delta_layers.len(),
            actual: session.gdn_layer_count(),
        });
    }

    // Always flush any deferred verified tokens before capturing checkpoint bytes!
    model.flush_pending_commit(session)?;

    let mut conv_states = Vec::with_capacity(layout.total_conv_bytes());
    let expected_gpu_ssm_bytes = layout.ssm_elements_per_layer * size_of::<f32>();

    let ssm_states = match layout.cached_state_format {
        CloverCachedStateFormat::ExactF32 => {
            let mut out = Vec::with_capacity(layout.total_ssm_bytes());
            for delta_idx in 0..layout.delta_layers.len() {
                let (conv, ssm) = session
                    .gdn_state(delta_idx)
                    .ok_or(CloverPrefixError::NoGatedDeltaLayer)?;
                if conv.len() != layout.conv_layer_bytes {
                    return Err(CloverPrefixError::SnapshotShapeMismatch {
                        part: "conv_state",
                        expected: layout.conv_layer_bytes,
                        actual: conv.len(),
                    });
                }
                if ssm.len() != expected_gpu_ssm_bytes {
                    return Err(CloverPrefixError::SnapshotShapeMismatch {
                        part: "ssm_state",
                        expected: expected_gpu_ssm_bytes,
                        actual: ssm.len(),
                    });
                }
                conv_states.extend_from_slice(conv.as_bytes());
                out.extend_from_slice(ssm.as_bytes());
            }
            out
        }
        CloverCachedStateFormat::Int8B32 => {
            let encoded_buf = model.device().buffer(layout.total_ssm_bytes())?;
            let shape = StateCodecShape::packed_i8_b32(1, layout.ssm_elements_per_layer)?;
            let enc = model.device().encode()?;
            for delta_idx in 0..layout.delta_layers.len() {
                let (conv, ssm) = session
                    .gdn_state(delta_idx)
                    .ok_or(CloverPrefixError::NoGatedDeltaLayer)?;
                if conv.len() != layout.conv_layer_bytes {
                    let _ = enc.finish();
                    return Err(CloverPrefixError::SnapshotShapeMismatch {
                        part: "conv_state",
                        expected: layout.conv_layer_bytes,
                        actual: conv.len(),
                    });
                }
                if ssm.len() != expected_gpu_ssm_bytes {
                    let _ = enc.finish();
                    return Err(CloverPrefixError::SnapshotShapeMismatch {
                        part: "ssm_state",
                        expected: expected_gpu_ssm_bytes,
                        actual: ssm.len(),
                    });
                }
                conv_states.extend_from_slice(conv.as_bytes());
                encode_state_codec_quantize_i8_b32(
                    &enc,
                    shape,
                    ssm,
                    0,
                    &encoded_buf,
                    delta_idx * layout.ssm_layer_bytes,
                )?;
            }
            enc.finish()?;
            encoded_buf.read_bytes()
        }
    };

    Ok(CloverGdnSnapshot {
        format: layout.cached_state_format,
        conv_states,
        ssm_states,
    })
}

/// Restore all GDN `conv_state` and `ssm_state` buffers on `session` from `snapshot`.
pub fn restore_gdn_state(
    session: &mut CloverSession,
    layout: &CloverStateLayout,
    snapshot: &CloverGdnSnapshot,
) -> Result<(), CloverPrefixError> {
    if layout.delta_layers.is_empty() {
        return Err(CloverPrefixError::NoGatedDeltaLayer);
    }
    if snapshot.format != layout.cached_state_format {
        return Err(CloverPrefixError::InvalidFormat(format!(
            "snapshot GDN format {:?} != layout {:?}",
            snapshot.format, layout.cached_state_format
        )));
    }
    if snapshot.conv_states.len() != layout.total_conv_bytes() {
        return Err(CloverPrefixError::SnapshotShapeMismatch {
            part: "conv_states",
            expected: layout.total_conv_bytes(),
            actual: snapshot.conv_states.len(),
        });
    }
    if snapshot.ssm_states.len() != layout.total_ssm_bytes() {
        return Err(CloverPrefixError::SnapshotShapeMismatch {
            part: "ssm_states",
            expected: layout.total_ssm_bytes(),
            actual: snapshot.ssm_states.len(),
        });
    }

    session.clear_pending_commit();
    for delta_idx in 0..layout.delta_layers.len() {
        let conv_off = delta_idx * layout.conv_layer_bytes;
        let (conv, _) = session
            .gdn_state_mut(delta_idx)
            .ok_or(CloverPrefixError::NoGatedDeltaLayer)?;
        conv.write_bytes(&snapshot.conv_states[conv_off..conv_off + layout.conv_layer_bytes])?;
    }

    match snapshot.format {
        CloverCachedStateFormat::ExactF32 => {
            for delta_idx in 0..layout.delta_layers.len() {
                let ssm_off = delta_idx * layout.ssm_layer_bytes;
                let (_, ssm) = session
                    .gdn_state_mut(delta_idx)
                    .ok_or(CloverPrefixError::NoGatedDeltaLayer)?;
                ssm.write_bytes(&snapshot.ssm_states[ssm_off..ssm_off + layout.ssm_layer_bytes])?;
            }
        }
        CloverCachedStateFormat::Int8B32 => {
            let staging = session.device().buffer_from_bytes(&snapshot.ssm_states)?;
            let shape = StateCodecShape::packed_i8_b32(1, layout.ssm_elements_per_layer)?;
            let enc = session.device().encode()?;
            for delta_idx in 0..layout.delta_layers.len() {
                let (_, ssm) = session
                    .gdn_state(delta_idx)
                    .ok_or(CloverPrefixError::NoGatedDeltaLayer)?;
                encode_state_codec_dequantize_i8_b32(
                    &enc,
                    shape,
                    &staging,
                    delta_idx * layout.ssm_layer_bytes,
                    ssm,
                    0,
                )?;
            }
            enc.finish()?;
        }
    }

    Ok(())
}

/// Flush pending deferred commits on `session` and capture a complete
/// [`CloverSessionSnapshot`] covering strictly `0..session.committed_len()`.
pub fn capture_snapshot(
    model: &CloverModel,
    session: &mut CloverSession,
    layout: &CloverStateLayout,
) -> Result<CloverSessionSnapshot, CloverPrefixError> {
    let gdn = capture_gdn_state(model, session, layout)?;
    let seq_len = session.committed_len();
    let num_pages = seq_len.div_ceil(layout.page_size);
    if session.pages().len() < num_pages {
        return Err(CloverPrefixError::PageIndexOutOfRange {
            page_index: num_pages.saturating_sub(1),
            pages: session.pages().len(),
        });
    }

    let mut kv_pages = Vec::with_capacity(num_pages * layout.page_bytes);
    for page_idx in 0..num_pages {
        let bytes = session.pages()[page_idx].as_bytes();
        if bytes.len() != layout.page_bytes {
            return Err(CloverPrefixError::PageLengthMismatch {
                page_index: page_idx,
                expected: layout.page_bytes,
                actual: bytes.len(),
            });
        }
        kv_pages.extend_from_slice(bytes);
    }

    Ok(CloverSessionSnapshot {
        seq_len,
        page_size: layout.page_size,
        kv_format: layout.kv_format,
        layout_digest: layout.layout_digest(),
        kv_pages,
        gdn,
    })
}

/// Restore a complete [`CloverSessionSnapshot`] (both KV pages and GDN states)
/// into `session`.
pub fn restore_snapshot(
    session: &mut CloverSession,
    layout: &CloverStateLayout,
    snapshot: &CloverSessionSnapshot,
) -> Result<(), CloverPrefixError> {
    let expected_digest = layout.layout_digest();
    if snapshot.layout_digest != expected_digest {
        return Err(CloverPrefixError::LayoutMismatch {
            expected: expected_digest,
            actual: snapshot.layout_digest,
        });
    }
    let num_pages = snapshot.seq_len.div_ceil(layout.page_size);
    let expected_kv_bytes = num_pages * layout.page_bytes;
    if snapshot.kv_pages.len() != expected_kv_bytes {
        return Err(CloverPrefixError::SnapshotShapeMismatch {
            part: "kv_pages",
            expected: expected_kv_bytes,
            actual: snapshot.kv_pages.len(),
        });
    }

    let mut pages = Vec::with_capacity(num_pages);
    for page_idx in 0..num_pages {
        let start = page_idx * layout.page_bytes;
        let page = Arc::new(session.kv_pool().allocate()?);
        page.write_bytes(&snapshot.kv_pages[start..start + layout.page_bytes])?;
        pages.push(page);
    }

    session.attach_pages_raw(pages, snapshot.seq_len)?;
    restore_gdn_state(session, layout, &snapshot.gdn)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_config() -> CloverMoeConfig {
        let json = r#"{
            "model_type": "clover_moe",
            "architectures": ["CloverMoeModelLM"],
            "hidden_size": 128,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "vocab_size": 256,
            "max_position_embeddings": 1024,
            "rms_norm_eps": 1e-6,
            "full_attention_interval": 4,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 32,
            "linear_conv_kernel_dim": 4,
            "num_experts": 16,
            "num_experts_per_tok": 4,
            "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 64,
            "num_shared_experts": 1,
            "block_size": 16,
            "mask_token_id": 250,
            "moe_block_coreset_enabled": true,
            "moe_block_coreset_top_p": 0.9,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000000.0,
                "partial_rotary_factor": 0.25
            }
        }"#;
        CloverMoeConfig::from_json_str(json).expect("valid test config")
    }

    #[test]
    fn namespace_digest_separates_formats_weights_and_salt() {
        let cfg = test_config();
        let l_bf16 = CloverStateLayout::new(
            &cfg,
            512,
            32,
            KvFormat::Bf16,
            CloverCachedStateFormat::ExactF32,
        )
        .unwrap();
        let l_int8 = CloverStateLayout::new(
            &cfg,
            512,
            32,
            KvFormat::Int8,
            CloverCachedStateFormat::ExactF32,
        )
        .unwrap();
        let l_i8b32 = CloverStateLayout::new(
            &cfg,
            512,
            32,
            KvFormat::Bf16,
            CloverCachedStateFormat::Int8B32,
        )
        .unwrap();

        let ns_base = l_bf16.namespace_digest("clover", "w1", "");
        assert_ne!(ns_base, l_int8.namespace_digest("clover", "w1", ""));
        assert_ne!(ns_base, l_i8b32.namespace_digest("clover", "w1", ""));
        assert_ne!(ns_base, l_bf16.namespace_digest("clover", "w2", ""));
        assert_ne!(ns_base, l_bf16.namespace_digest("clover", "w1", "salt"));
        assert_eq!(l_bf16.attention_layers(), &[3]);
        assert_eq!(l_bf16.delta_layers(), &[0, 1, 2]);
    }

    #[test]
    fn wire_codec_roundtrips_and_rejects_corruption_and_mismatches() {
        let cfg = test_config();
        let layout = CloverStateLayout::new(
            &cfg,
            512,
            32,
            KvFormat::Bf16,
            CloverCachedStateFormat::ExactF32,
        )
        .unwrap();
        let other_kv_layout = CloverStateLayout::new(
            &cfg,
            512,
            32,
            KvFormat::Int8,
            CloverCachedStateFormat::ExactF32,
        )
        .unwrap();

        let seq_len = 37usize;
        let num_pages = seq_len.div_ceil(layout.page_size());
        let snap = CloverSessionSnapshot {
            seq_len,
            page_size: layout.page_size(),
            kv_format: layout.kv_format(),
            layout_digest: layout.layout_digest(),
            kv_pages: vec![0xA5u8; num_pages * layout.page_bytes()],
            gdn: CloverGdnSnapshot {
                format: CloverCachedStateFormat::ExactF32,
                conv_states: vec![0x3Cu8; layout.total_conv_bytes()],
                ssm_states: vec![0x5Au8; layout.total_ssm_bytes()],
            },
        };

        let bytes = snap.to_bytes(&layout).expect("serialize");
        assert_eq!(bytes.len(), layout.snapshot_bytes(seq_len));
        let decoded = CloverSessionSnapshot::from_bytes(&bytes, &layout).expect("decode");
        assert_eq!(decoded, snap);

        // Wrong layout / KvFormat rejected.
        assert!(CloverSessionSnapshot::from_bytes(&bytes, &other_kv_layout).is_err());

        // Flipped byte in header rejected.
        let mut bad_hdr = bytes.clone();
        bad_hdr[12] ^= 0x01;
        assert!(matches!(
            CloverSessionSnapshot::from_bytes(&bad_hdr, &layout),
            Err(CloverPrefixError::CorruptSnapshot(_))
        ));

        // Flipped byte in payload rejected.
        let mut bad_payload = bytes.clone();
        bad_payload[SNAPSHOT_HEADER_BYTES + 10] ^= 0x80;
        assert!(matches!(
            CloverSessionSnapshot::from_bytes(&bad_payload, &layout),
            Err(CloverPrefixError::CorruptSnapshot(_))
        ));

        // Flipped byte in checksum footer rejected.
        let mut bad_footer = bytes.clone();
        *bad_footer.last_mut().unwrap() ^= 0xFF;
        assert!(matches!(
            CloverSessionSnapshot::from_bytes(&bad_footer, &layout),
            Err(CloverPrefixError::CorruptSnapshot(_))
        ));

        // Truncated buffer rejected.
        assert!(matches!(
            CloverSessionSnapshot::from_bytes(&bytes[..bytes.len() - 1], &layout),
            Err(CloverPrefixError::CorruptSnapshot(_))
        ));
    }
}
