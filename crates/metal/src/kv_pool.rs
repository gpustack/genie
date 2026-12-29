//! Unified Metal physical page pool and PagedAttention encoders.
//!
//! Full-attention KV pages live in one 64-byte-aligned `MTLStorageModeShared`
//! Metal buffer organized by physical slot (`slot_id`). Each slot stores
//! `page_size` tokens across every full-attention layer in FP32, BF16, or
//! per-token per-KV-head symmetric INT8.
//!
//! Sharing a `PhysicalPage` behind an `Arc` lets multiple concurrent requests
//! and the radix prefix tree reference the exact same GPU memory with zero
//! copies, while `as_bytes()` exposes the unified-memory slice directly for
//! Cold Tier SSD persistence.

use std::fmt;
use std::str::FromStr;
use std::sync::{Arc, Mutex};

use crate::nn::{AttentionShape, AttentionSplitShape, Buffer, Encoder, GpuError, SIMDGROUP_WIDTH};

/// Default tokens per physical KV cache page.
pub const DEFAULT_KV_PAGE_SIZE: usize = 32;

/// Default tokens per fixed-size page in [`PagedArenaPool`].
///
/// Divisible by both `DEFAULT_KV_PAGE_SIZE` (`32`) and block-indexer compress
/// ratios (`4`), and aligns standard KV row strides to Apple Silicon's `16 KiB`
/// OS VM page size for clean `madvise(MADV_FREE_REUSABLE)` reclamation.
pub const DEFAULT_PAGED_ARENA_PAGE_TOKENS: usize = 1024;

/// Paged multi-row (`q_len = 2..=16`) attention kernels in `nn_attn_paged.metal`.
pub const PAGED_MULTIROW_KERNELS: &[&str] = &[
    "attention_multirow_paged_ds1_fp32",
    "attention_multirow_paged_ds1_bf16",
    "attention_multirow_paged_ds1_int8",
    "attention_multirow_paged_ds2_fp32",
    "attention_multirow_paged_ds2_bf16",
    "attention_multirow_paged_ds2_int8",
    PAGED_MULTIROW_COMBINE_KERNEL,
];

/// Split-K merge kernel for paged multi-row attention.
pub const PAGED_MULTIROW_COMBINE_KERNEL: &str = "attention_multirow_combine_paged";

/// Batched split-K merge kernel for multi-lane speculative paged multi-row attention.
pub const PAGED_MULTIROW_COMBINE_BATCH_KERNEL: &str = "attention_multirow_combine_batch_paged";

/// Every paged KV kernel in `nn_attn_paged.metal`.
pub const PAGED_KV_KERNELS: &[&str] = &[
    "rope_k_paged_fp32",
    "rope_k_paged_bf16",
    "rope_k_paged_int8",
    "mrope_k_paged_fp32",
    "mrope_k_paged_bf16",
    "mrope_k_paged_int8",
    "cache_write_v_paged_fp32",
    "cache_write_v_paged_bf16",
    "cache_write_v_paged_int8",
    "cache_write_v_paged_strided_fp32",
    "cache_write_v_paged_strided_bf16",
    "cache_write_v_paged_strided_int8",
    "attention_paged_fp32",
    "attention_paged_bf16",
    "attention_paged_int8",
    "attention_gqa_paged_fp32",
    "attention_gqa_paged_bf16",
    "attention_gqa_paged_int8",
    "attention_split_online_paged_fp32",
    "attention_split_online_paged_bf16",
    "attention_split_online_paged_int8",
    "attention_multirow_paged_ds1_fp32",
    "attention_multirow_paged_ds1_bf16",
    "attention_multirow_paged_ds1_int8",
    "attention_multirow_paged_ds2_fp32",
    "attention_multirow_paged_ds2_bf16",
    "attention_multirow_paged_ds2_int8",
    PAGED_MULTIROW_COMBINE_KERNEL,
    "rope_qkv_paged_batch_tree_fp32",
    "rope_qkv_paged_batch_tree_bf16",
    "rope_qkv_paged_batch_tree_int8",
    "attention_multirow_paged_batch_tree_ds1_fp32",
    "attention_multirow_paged_batch_tree_ds1_bf16",
    "attention_multirow_paged_batch_tree_ds1_int8",
    "attention_multirow_paged_batch_tree_ds2_fp32",
    "attention_multirow_paged_batch_tree_ds2_bf16",
    "attention_multirow_paged_batch_tree_ds2_int8",
    PAGED_MULTIROW_COMBINE_BATCH_KERNEL,
    "attention_paged_batch_decode_fp32",
    "attention_paged_batch_decode_bf16",
    "attention_paged_batch_decode_int8",
    "rope_qgate_kv_paged_batch_fp32",
    "rope_qgate_kv_paged_batch_bf16",
    "rope_qgate_kv_paged_batch_int8",
    "dsa_mqa_paged_hd256_bf16",
    "dsa_mqa_paged_hd256_int8",
];

/// Storage precision of the full-attention KV cache.
///
/// Gated DeltaNet recurrent/convolution states stay in FP32 regardless of
/// `KvFormat`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KvFormat {
    /// 32-bit float KV storage (reference precision).
    Fp32,
    /// 16-bit bfloat KV storage (default: 2x smaller than FP32, FP32 dynamic range).
    #[default]
    Bf16,
    /// Symmetric per-token per-KV-head INT8 storage with FP32 scales (~4x smaller).
    Int8,
    /// Full-head folded-Hadamard 2D VQ KV storage (`4`-bit Keys + `3`-bit split-plane
    /// Values, `Fp16` norm-correcting scales, `4.41x`–`4.49x` smaller than `Bf16`).
    HqK4V3,
}

impl KvFormat {
    /// Canonical lowercase name used on the CLI and in cache namespace identities.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fp32 => "fp32",
            Self::Bf16 => "bf16",
            Self::Int8 => "int8",
            Self::HqK4V3 => "hqk4v3",
        }
    }

    /// Cache namespace identity string for `PrefixCache` and `ColdTier`.
    ///
    /// For `HqK4V3`, includes the rotation kind, seed schedule version, and
    /// canonical codebook digest so codec changes invalidate cached pages safely.
    pub fn cache_namespace_tag(self) -> String {
        match self {
            Self::Fp32 | Self::Bf16 | Self::Int8 => self.as_str().to_owned(),
            Self::HqK4V3 => crate::hq_kv::hq_kv_namespace_tag(),
        }
    }

    /// Packed Key payload bytes per token per KV head for `head_dim`.
    pub const fn k_row_bytes(self, head_dim: usize) -> usize {
        match self {
            Self::Fp32 => head_dim * 4,
            Self::Bf16 => head_dim * 2,
            Self::Int8 => head_dim,
            Self::HqK4V3 => crate::hq_kv::hq_k4_row_bytes(head_dim),
        }
    }

    /// Packed Value payload bytes per token per KV head for `head_dim`.
    pub const fn v_row_bytes(self, head_dim: usize) -> usize {
        match self {
            Self::Fp32 => head_dim * 4,
            Self::Bf16 => head_dim * 2,
            Self::Int8 => head_dim,
            Self::HqK4V3 => crate::hq_kv::hq_v3_row_bytes(head_dim),
        }
    }

    /// Scale bytes per token per KV head for Keys (`0` for `Fp32`/`Bf16`, `4` for `Int8`, `2` for `HqK4V3`).
    pub const fn k_scale_bytes(self) -> usize {
        match self {
            Self::Fp32 | Self::Bf16 => 0,
            Self::Int8 => 4,
            Self::HqK4V3 => crate::hq_kv::HQ_SCALE_BYTES,
        }
    }

    /// Scale bytes per token per KV head for Values (`0` for `Fp32`/`Bf16`, `4` for `Int8`, `2` for `HqK4V3`).
    pub const fn v_scale_bytes(self) -> usize {
        match self {
            Self::Fp32 | Self::Bf16 => 0,
            Self::Int8 => 4,
            Self::HqK4V3 => crate::hq_kv::HQ_SCALE_BYTES,
        }
    }

    /// Total unaligned K+V payload + scale bytes per token per KV head for `head_dim`.
    pub const fn bytes_per_token_per_head(self, head_dim: usize) -> usize {
        self.k_row_bytes(head_dim)
            + self.k_scale_bytes()
            + self.v_row_bytes(head_dim)
            + self.v_scale_bytes()
    }

    /// Whether this format stores wide uncompressed floating-point elements (`Fp32`/`Bf16`).
    pub const fn is_wide_float(self) -> bool {
        matches!(self, Self::Fp32 | Self::Bf16)
    }

    /// Effective average bytes per K/V scalar element (for Roofline bandwidth estimates).
    pub const fn effective_elem_bytes(self) -> f64 {
        match self {
            Self::Fp32 => 4.0,
            Self::Bf16 => 2.0,
            Self::Int8 => 1.03125,
            Self::HqK4V3 => 0.453125,
        }
    }

    /// Exact scalar element width for uniform-width formats (`Fp32`, `Bf16`, `Int8`),
    /// returning `None` for sub-byte asymmetric `HqK4V3`.
    pub const fn scalar_element_bytes(self) -> Option<usize> {
        match self {
            Self::Fp32 => Some(4),
            Self::Bf16 => Some(2),
            Self::Int8 => Some(1),
            Self::HqK4V3 => None,
        }
    }

    fn rope_k_kernel(self) -> Result<&'static str, GpuError> {
        match self {
            Self::Fp32 => Ok("rope_k_paged_fp32"),
            Self::Bf16 => Ok("rope_k_paged_bf16"),
            Self::Int8 => Ok("rope_k_paged_int8"),
            Self::HqK4V3 => Err(GpuError::Encode(
                "KvFormat::HqK4V3 requires encode_rope_k_paged_hqk4v3 with HqCodebookTables".into(),
            )),
        }
    }

    fn mrope_k_kernel(self) -> Result<&'static str, GpuError> {
        match self {
            Self::Fp32 => Ok("mrope_k_paged_fp32"),
            Self::Bf16 => Ok("mrope_k_paged_bf16"),
            Self::Int8 => Ok("mrope_k_paged_int8"),
            Self::HqK4V3 => Err(GpuError::Encode(
                "KvFormat::HqK4V3 requires encode_mrope_k_paged_hqk4v3 with HqCodebookTables"
                    .into(),
            )),
        }
    }

    fn write_v_kernel(self) -> Result<&'static str, GpuError> {
        match self {
            Self::Fp32 => Ok("cache_write_v_paged_fp32"),
            Self::Bf16 => Ok("cache_write_v_paged_bf16"),
            Self::Int8 => Ok("cache_write_v_paged_int8"),
            Self::HqK4V3 => Err(GpuError::Encode(
                "KvFormat::HqK4V3 requires encode_cache_write_v_paged_hqk4v3 with HqCodebookTables"
                    .into(),
            )),
        }
    }

    fn write_v_strided_kernel(self) -> Result<&'static str, GpuError> {
        match self {
            Self::Fp32 => Ok("cache_write_v_paged_strided_fp32"),
            Self::Bf16 => Ok("cache_write_v_paged_strided_bf16"),
            Self::Int8 => Ok("cache_write_v_paged_strided_int8"),
            Self::HqK4V3 => Err(GpuError::Encode(
                "KvFormat::HqK4V3 requires encode_cache_write_v_paged_strided_hqk4v3 with HqCodebookTables"
                    .into(),
            )),
        }
    }

    fn attention_kernel(self) -> Result<&'static str, GpuError> {
        match self {
            Self::Fp32 => Ok("attention_paged_fp32"),
            Self::Bf16 => Ok("attention_paged_bf16"),
            Self::Int8 => Ok("attention_paged_int8"),
            Self::HqK4V3 => Err(GpuError::Encode(
                "KvFormat::HqK4V3 requires encode_attention_paged_hqk4v3 with HqCodebookTables"
                    .into(),
            )),
        }
    }

    fn attention_gqa_kernel(self) -> Result<&'static str, GpuError> {
        match self {
            Self::Fp32 => Ok("attention_gqa_paged_fp32"),
            Self::Bf16 => Ok("attention_gqa_paged_bf16"),
            Self::Int8 => Ok("attention_gqa_paged_int8"),
            Self::HqK4V3 => Err(GpuError::Encode(
                "KvFormat::HqK4V3 requires encode_attention_paged_hqk4v3 with HqCodebookTables"
                    .into(),
            )),
        }
    }

    fn attention_split_online_kernel(self) -> Result<&'static str, GpuError> {
        match self {
            Self::Fp32 => Ok("attention_split_online_paged_fp32"),
            Self::Bf16 => Ok("attention_split_online_paged_bf16"),
            Self::Int8 => Ok("attention_split_online_paged_int8"),
            Self::HqK4V3 => Err(GpuError::Encode(
                "KvFormat::HqK4V3 requires encode_attention_split_online_paged_hqk4v3 with HqCodebookTables"
                    .into(),
            )),
        }
    }

    fn attention_multirow_kernel(self, ds: usize) -> Result<&'static str, GpuError> {
        match (self, ds) {
            (Self::Fp32, 1) => Ok("attention_multirow_paged_ds1_fp32"),
            (Self::Bf16, 1) => Ok("attention_multirow_paged_ds1_bf16"),
            (Self::Int8, 1) => Ok("attention_multirow_paged_ds1_int8"),
            (Self::Fp32, _) => Ok("attention_multirow_paged_ds2_fp32"),
            (Self::Bf16, _) => Ok("attention_multirow_paged_ds2_bf16"),
            (Self::Int8, _) => Ok("attention_multirow_paged_ds2_int8"),
            (Self::HqK4V3, _) => Err(GpuError::Encode(
                "KvFormat::HqK4V3 does not use Metal 3 multirow paged kernels".into(),
            )),
        }
    }

    fn rope_qkv_batch_tree_kernel(self) -> Result<&'static str, GpuError> {
        match self {
            Self::Fp32 => Ok("rope_qkv_paged_batch_tree_fp32"),
            Self::Bf16 => Ok("rope_qkv_paged_batch_tree_bf16"),
            Self::Int8 => Ok("rope_qkv_paged_batch_tree_int8"),
            Self::HqK4V3 => Err(GpuError::Encode(
                "KvFormat::HqK4V3 requires encode_hq_kv_* tree write path".into(),
            )),
        }
    }

    /// Kernel name for [`encode_attention_multirow_paged_batch_tree`] at head-dim split `ds`.
    pub const fn attention_multirow_batch_tree_kernel(self, ds: usize) -> Option<&'static str> {
        match (self, ds) {
            (Self::Fp32, 1) => Some("attention_multirow_paged_batch_tree_ds1_fp32"),
            (Self::Bf16, 1) => Some("attention_multirow_paged_batch_tree_ds1_bf16"),
            (Self::Int8, 1) => Some("attention_multirow_paged_batch_tree_ds1_int8"),
            (Self::Fp32, _) => Some("attention_multirow_paged_batch_tree_ds2_fp32"),
            (Self::Bf16, _) => Some("attention_multirow_paged_batch_tree_ds2_bf16"),
            (Self::Int8, _) => Some("attention_multirow_paged_batch_tree_ds2_int8"),
            (Self::HqK4V3, _) => None,
        }
    }

    /// Kernel name for [`encode_attention_paged_batch_decode`].
    pub const fn attention_batch_decode_kernel(self) -> Option<&'static str> {
        match self {
            Self::Fp32 => Some("attention_paged_batch_decode_fp32"),
            Self::Bf16 => Some("attention_paged_batch_decode_bf16"),
            Self::Int8 => Some("attention_paged_batch_decode_int8"),
            Self::HqK4V3 => None,
        }
    }

    /// Kernel name for [`encode_rope_qgate_kv_paged_batch`].
    pub const fn rope_qgate_kv_batch_kernel(self) -> Option<&'static str> {
        match self {
            Self::Fp32 => Some("rope_qgate_kv_paged_batch_fp32"),
            Self::Bf16 => Some("rope_qgate_kv_paged_batch_bf16"),
            Self::Int8 => Some("rope_qgate_kv_paged_batch_int8"),
            Self::HqK4V3 => None,
        }
    }
}

impl fmt::Display for KvFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for KvFormat {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "fp32" | "f32" => Ok(Self::Fp32),
            "bf16" => Ok(Self::Bf16),
            "int8" | "q8" => Ok(Self::Int8),
            "hqk4v3" => Ok(Self::HqK4V3),
            other => Err(format!(
                "unsupported KV format {other:?}; expected one of: bf16, int8, hqk4v3, fp32"
            )),
        }
    }
}

const fn align64(bytes: usize) -> usize {
    bytes.div_ceil(64) * 64
}

#[cfg(target_os = "macos")]
use crate::darwin_vm;

/// Byte offsets of every full-attention layer inside one physical page slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvPoolLayout {
    pub format: KvFormat,
    pub num_attn_layers: usize,
    pub page_size: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    k_data_bytes: usize,
    k_scale_bytes: usize,
    v_data_bytes: usize,
    v_scale_bytes: usize,
    layer_bytes: usize,
    slot_bytes: usize,
}

impl KvPoolLayout {
    /// Compute the 64-byte-aligned slot layout for a model's full-attention layers.
    pub fn new(
        format: KvFormat,
        num_attn_layers: usize,
        page_size: usize,
        kv_heads: usize,
        head_dim: usize,
    ) -> Result<Self, GpuError> {
        if page_size == 0 || kv_heads == 0 || head_dim == 0 {
            return Err(GpuError::Encode(
                "KV pool layout requires non-zero page_size, kv_heads, and head_dim".into(),
            ));
        }
        if head_dim > 512 {
            return Err(GpuError::Encode(format!(
                "paged KV kernels support head_dim <= 512, got {head_dim}"
            )));
        }
        if format == KvFormat::HqK4V3 {
            if !crate::hq_kv::is_supported_hq_head_dim(head_dim) {
                return Err(GpuError::Encode(format!(
                    "KvFormat::HqK4V3 requires head_dim in {{128, 256}}, got {head_dim}"
                )));
            }
            if !page_size.is_multiple_of(16) {
                return Err(GpuError::Encode(format!(
                    "KvFormat::HqK4V3 requires page_size divisible by 16, got {page_size}"
                )));
            }
        }
        let raw_k = page_size
            .checked_mul(kv_heads)
            .and_then(|v| v.checked_mul(format.k_row_bytes(head_dim)))
            .ok_or_else(|| GpuError::Encode("KV page K data bytes overflow".into()))?;
        let raw_v = page_size
            .checked_mul(kv_heads)
            .and_then(|v| v.checked_mul(format.v_row_bytes(head_dim)))
            .ok_or_else(|| GpuError::Encode("KV page V data bytes overflow".into()))?;
        let k_data_bytes = align64(raw_k);
        let v_data_bytes = align64(raw_v);
        let k_scale_bytes = if format.k_scale_bytes() == 0 {
            0
        } else {
            align64(
                page_size
                    .checked_mul(kv_heads)
                    .and_then(|v| v.checked_mul(format.k_scale_bytes()))
                    .ok_or_else(|| GpuError::Encode("KV K scale bytes overflow".into()))?,
            )
        };
        let v_scale_bytes = if format.v_scale_bytes() == 0 {
            0
        } else {
            align64(
                page_size
                    .checked_mul(kv_heads)
                    .and_then(|v| v.checked_mul(format.v_scale_bytes()))
                    .ok_or_else(|| GpuError::Encode("KV V scale bytes overflow".into()))?,
            )
        };
        let layer_bytes = k_data_bytes
            .checked_add(k_scale_bytes)
            .and_then(|v| v.checked_add(v_data_bytes))
            .and_then(|v| v.checked_add(v_scale_bytes))
            .ok_or_else(|| GpuError::Encode("KV layer bytes overflow".into()))?;
        let slot_bytes = layer_bytes
            .checked_mul(num_attn_layers)
            .ok_or_else(|| GpuError::Encode("KV slot bytes overflow".into()))?;
        Ok(Self {
            format,
            num_attn_layers,
            page_size,
            kv_heads,
            head_dim,
            k_data_bytes,
            k_scale_bytes,
            v_data_bytes,
            v_scale_bytes,
            layer_bytes,
            slot_bytes,
        })
    }

    /// Total bytes occupied by one physical page slot across all full-attention layers.
    pub const fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    /// Total bytes occupied by one full-attention layer inside a physical page slot.
    pub const fn layer_bytes(&self) -> usize {
        self.layer_bytes
    }

    /// Byte offset of K data for full-attention layer ordinal `attn_layer` (`0..num_attn_layers`).
    pub const fn k_offset(&self, attn_layer: usize) -> u32 {
        (attn_layer * self.layer_bytes) as u32
    }

    /// Byte offset of K scales for `attn_layer` (0 when format has no K scales).
    pub const fn k_scale_offset(&self, attn_layer: usize) -> u32 {
        if self.k_scale_bytes == 0 {
            0
        } else {
            (attn_layer * self.layer_bytes + self.k_data_bytes) as u32
        }
    }

    /// Byte offset of V data for full-attention layer ordinal `attn_layer`.
    pub const fn v_offset(&self, attn_layer: usize) -> u32 {
        (attn_layer * self.layer_bytes + self.k_data_bytes + self.k_scale_bytes) as u32
    }

    /// Byte offset of V scales for `attn_layer` (0 when format has no V scales).
    pub const fn v_scale_offset(&self, attn_layer: usize) -> u32 {
        if self.v_scale_bytes == 0 {
            0
        } else {
            (attn_layer * self.layer_bytes
                + self.k_data_bytes
                + self.k_scale_bytes
                + self.v_data_bytes) as u32
        }
    }
}

/// Shared unified-memory physical page pool for PagedAttention and zero-copy RadixCache.
///
/// On macOS, pools of at least one OS VM page reserve an anonymous virtual arena
/// wrapped via `newBufferWithBytesNoCopy` so untouched tail pages never bloat
/// startup physical footprint, and released page-aligned slots are returned via
/// `madvise(MADV_FREE_REUSABLE)`.
pub struct KvPagePool {
    buffer: Buffer,
    layout: KvPoolLayout,
    capacity_pages: usize,
    demand_paged: bool,
    os_page_size: usize,
    free_list: Mutex<Vec<u32>>,
}

impl fmt::Debug for KvPagePool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KvPagePool")
            .field("format", &self.layout.format)
            .field("capacity_pages", &self.capacity_pages)
            .field("free_pages", &self.free_pages())
            .field("slot_bytes", &self.layout.slot_bytes)
            .field("demand_paged", &self.demand_paged)
            .finish()
    }
}

impl KvPagePool {
    /// Allocate a unified-memory pool holding `capacity_pages` physical slots.
    pub fn new(
        device: &crate::nn::Device,
        layout: KvPoolLayout,
        capacity_pages: usize,
    ) -> Result<Arc<Self>, GpuError> {
        if capacity_pages == 0 {
            return Err(GpuError::Encode(
                "KV page pool requires at least 1 physical page".into(),
            ));
        }
        let total_bytes = layout
            .slot_bytes
            .checked_mul(capacity_pages)
            .ok_or_else(|| GpuError::Encode("KV page pool byte size overflow".into()))?;
        // A model with 0 full-attention layers still allocates a 64-byte dummy buffer.
        let alloc_bytes = total_bytes.max(64);
        let (buffer, demand_paged, os_page_size) =
            crate::darwin_vm::allocate_demand_paged_buffer(device, alloc_bytes, true)?;
        // Store slots in reverse so pop() hands out 0, 1, 2, ... sequentially.
        let free_list: Vec<u32> = (0..capacity_pages as u32).rev().collect();
        Ok(Arc::new(Self {
            buffer,
            layout,
            capacity_pages,
            demand_paged,
            os_page_size,
            free_list: Mutex::new(free_list),
        }))
    }

    /// Whether this pool is backed by a demand-paged virtual arena rather than an
    /// eagerly wired Metal allocation.
    pub const fn is_demand_paged(&self) -> bool {
        self.demand_paged
    }

    /// Allocate one physical page slot from the free list.
    pub fn allocate(self: &Arc<Self>) -> Result<PhysicalPage, GpuError> {
        let slot = self
            .free_list
            .lock()
            .expect("KV page pool lock poisoned")
            .pop()
            .ok_or_else(|| {
                GpuError::Encode(format!(
                    "KV page pool exhausted ({} pages capacity, {} bytes/page)",
                    self.capacity_pages, self.layout.slot_bytes
                ))
            })?;
        Ok(PhysicalPage {
            pool: Arc::clone(self),
            slot,
        })
    }

    /// Underlying unified-memory Metal buffer bound by paged attention kernels.
    pub fn buffer(&self) -> &Buffer {
        &self.buffer
    }

    /// Slot geometry and format.
    pub const fn layout(&self) -> KvPoolLayout {
        self.layout
    }

    /// KV storage format.
    pub const fn format(&self) -> KvFormat {
        self.layout.format
    }

    /// Total physical page slots in this pool.
    pub const fn capacity_pages(&self) -> usize {
        self.capacity_pages
    }

    /// Number of currently unallocated physical slots.
    pub fn free_pages(&self) -> usize {
        self.free_list
            .lock()
            .expect("KV page pool lock poisoned")
            .len()
    }

    /// Number of currently allocated physical slots.
    pub fn used_pages(&self) -> usize {
        self.capacity_pages.saturating_sub(self.free_pages())
    }

    /// Total device bytes reserved by this pool.
    pub fn total_bytes(&self) -> u64 {
        self.buffer.len() as u64
    }

    fn release_slot(&self, slot: u32) {
        #[cfg(target_os = "macos")]
        if self.demand_paged && self.layout.slot_bytes >= self.os_page_size {
            let slot_start = (slot as usize).saturating_mul(self.layout.slot_bytes);
            let _ = darwin_vm::advise_reusable(
                self.buffer.contents_ptr(),
                slot_start,
                self.layout.slot_bytes,
                self.os_page_size,
            );
        }
        self.free_list
            .lock()
            .expect("KV page pool lock poisoned")
            .push(slot);
    }
}

/// Telemetry snapshot for a [`PagedArenaPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagedArenaPoolStats {
    pub page_tokens: usize,
    pub used_pages: usize,
    pub free_pages: usize,
    pub total_minted_pages: usize,
    pub peak_used_pages: usize,
    pub recycled_allocations: u64,
    pub reclaimed_bytes: u64,
}

#[derive(Debug)]
struct PagedArenaPoolInner {
    free_pages: Vec<u32>,
    next_page_id: u32,
    used_pages: usize,
    peak_used_pages: usize,
    recycled_allocations: u64,
    reclaimed_bytes: u64,
}

/// Model-agnostic fixed-size page pool coordinating demand-paged virtual
/// linear-stride KV arenas across concurrent lanes.
///
/// Replaces monolithic power-of-two doubling session reallocations (which cause
/// 65K -> 131K 3x RSS spikes and synchronous CPU copies) by reserving stable
/// demand-paged virtual arenas once per lane while leasing and recycling
/// fixed-size token pages across lanes on demand.
#[derive(Debug)]
pub struct PagedArenaPool {
    page_tokens: usize,
    max_pages: Option<usize>,
    inner: Mutex<PagedArenaPoolInner>,
}

impl PagedArenaPool {
    /// Create a shared paged arena pool with fixed `page_tokens` per page and
    /// an optional hard cap of `max_pages` across all active lanes.
    pub fn new(page_tokens: usize, max_pages: Option<usize>) -> Result<Arc<Self>, GpuError> {
        if page_tokens == 0 {
            return Err(GpuError::Encode(
                "paged arena pool requires non-zero page_tokens".into(),
            ));
        }
        if max_pages == Some(0) {
            return Err(GpuError::Encode(
                "paged arena pool max_pages must be non-zero when bounded".into(),
            ));
        }
        Ok(Arc::new(Self {
            page_tokens,
            max_pages,
            inner: Mutex::new(PagedArenaPoolInner {
                free_pages: Vec::new(),
                next_page_id: 0,
                used_pages: 0,
                peak_used_pages: 0,
                recycled_allocations: 0,
                reclaimed_bytes: 0,
            }),
        }))
    }

    /// Fixed token span covered by each logical page in this pool.
    pub const fn page_tokens(&self) -> usize {
        self.page_tokens
    }

    /// Optional hard limit on total physical pages across all lanes.
    pub const fn max_pages(&self) -> Option<usize> {
        self.max_pages
    }

    /// Acquire an empty per-lane page lease bound to this pool.
    pub fn acquire_lease(self: &Arc<Self>) -> PagedArenaLease {
        PagedArenaLease {
            pool: Arc::clone(self),
            pages: Vec::new(),
        }
    }

    /// Current page usage and cross-lane recycling counters.
    pub fn stats(&self) -> PagedArenaPoolStats {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        PagedArenaPoolStats {
            page_tokens: self.page_tokens,
            used_pages: guard.used_pages,
            free_pages: guard.free_pages.len(),
            total_minted_pages: guard.next_page_id as usize,
            peak_used_pages: guard.peak_used_pages,
            recycled_allocations: guard.recycled_allocations,
            reclaimed_bytes: guard.reclaimed_bytes,
        }
    }

    /// Record physical bytes advised reusable back to the OS VM.
    pub fn record_reclaimed_bytes(&self, bytes: usize) {
        if bytes == 0 {
            return;
        }
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.reclaimed_bytes = guard.reclaimed_bytes.saturating_add(bytes as u64);
    }

    fn allocate_pages(&self, count: usize, dst: &mut Vec<u32>) -> Result<(), GpuError> {
        if count == 0 {
            return Ok(());
        }
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let from_free = count.min(guard.free_pages.len());
        let need_mint = count - from_free;
        if let Some(limit) = self.max_pages {
            let new_total = (guard.next_page_id as usize).saturating_add(need_mint);
            if new_total > limit {
                return Err(GpuError::Encode(format!(
                    "paged arena pool exhausted: requested {count} pages ({need_mint} new), used={}, free={}, max={limit}",
                    guard.used_pages,
                    guard.free_pages.len()
                )));
            }
        }
        dst.reserve(count);
        for _ in 0..from_free {
            let page_id = guard
                .free_pages
                .pop()
                .expect("checked free_pages.len() >= from_free");
            dst.push(page_id);
        }
        guard.recycled_allocations = guard.recycled_allocations.saturating_add(from_free as u64);
        for _ in 0..need_mint {
            let page_id = guard.next_page_id;
            guard.next_page_id = guard
                .next_page_id
                .checked_add(1)
                .ok_or_else(|| GpuError::Encode("paged arena pool page_id overflow".into()))?;
            dst.push(page_id);
        }
        guard.used_pages = guard.used_pages.saturating_add(count);
        guard.peak_used_pages = guard.peak_used_pages.max(guard.used_pages);
        Ok(())
    }

    fn release_pages(&self, pages: &[u32]) {
        if pages.is_empty() {
            return;
        }
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.free_pages.extend_from_slice(pages);
        guard.used_pages = guard.used_pages.saturating_sub(pages.len());
    }
}

/// Per-lane RAII lease of fixed-size pages from a shared [`PagedArenaPool`].
///
/// Growing a lane acquires only the newly needed fixed-size pages (never
/// doubling). Shrinking or dropping a lane returns all freed page IDs to the
/// pool immediately so concurrent lanes recycle them.
#[derive(Debug)]
pub struct PagedArenaLease {
    pool: Arc<PagedArenaPool>,
    pages: Vec<u32>,
}

impl PagedArenaLease {
    /// Owning shared pool.
    pub fn pool(&self) -> &Arc<PagedArenaPool> {
        &self.pool
    }

    /// Number of fixed-size pages currently leased by this lane.
    pub fn committed_pages(&self) -> usize {
        self.pages.len()
    }

    /// Total token capacity covered by the currently leased pages.
    pub fn committed_tokens(&self) -> usize {
        self.pages.len().saturating_mul(self.pool.page_tokens)
    }

    /// Leased physical page IDs in logical page order.
    pub fn page_ids(&self) -> &[u32] {
        &self.pages
    }

    /// Ensure at least enough fixed-size pages are leased to cover
    /// `needed_tokens`, returning the number of newly acquired pages.
    pub fn ensure_tokens(&mut self, needed_tokens: usize) -> Result<usize, GpuError> {
        let needed_pages = needed_tokens.div_ceil(self.pool.page_tokens);
        if needed_pages <= self.pages.len() {
            return Ok(0);
        }
        let delta = needed_pages - self.pages.len();
        self.pool.allocate_pages(delta, &mut self.pages)?;
        Ok(delta)
    }

    /// Release all pages strictly above `keep_tokens` back to the shared pool.
    ///
    /// Returns `(start_released_token, released_token_count)` so the caller can
    /// mark the released virtual ranges reusable via
    /// [`PagedArenaBuffer::advise_release_rows`].
    pub fn release_above_tokens(&mut self, keep_tokens: usize) -> (usize, usize) {
        let keep_pages = keep_tokens.div_ceil(self.pool.page_tokens);
        if keep_pages >= self.pages.len() {
            return (self.committed_tokens(), 0);
        }
        let released_count = self.pages.len() - keep_pages;
        self.pool.release_pages(&self.pages[keep_pages..]);
        self.pages.truncate(keep_pages);
        let start_tok = keep_pages.saturating_mul(self.pool.page_tokens);
        let released_toks = released_count.saturating_mul(self.pool.page_tokens);
        (start_tok, released_toks)
    }
}

impl Drop for PagedArenaLease {
    fn drop(&mut self) {
        if !self.pages.is_empty() {
            self.pool.release_pages(&self.pages);
            self.pages.clear();
        }
    }
}

/// Contiguous virtual-address Metal buffer backed by demand-paged anonymous VM
/// on macOS for zero-reallocation linear-stride KV and indexer caches.
///
/// Untouched tail pages consume zero physical RAM, growth across 65K+ token
/// boundaries requires zero buffer reallocations or CPU copies, and released
/// pages are returned to macOS immediately via `madvise(MADV_FREE_REUSABLE)`.
pub struct PagedArenaBuffer {
    buffer: Buffer,
    capacity_tokens: usize,
    row_bytes: usize,
    demand_paged: bool,
    os_page_size: usize,
}

impl fmt::Debug for PagedArenaBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PagedArenaBuffer")
            .field("capacity_tokens", &self.capacity_tokens)
            .field("row_bytes", &self.row_bytes)
            .field("demand_paged", &self.demand_paged)
            .field("bytes", &self.buffer.len())
            .finish()
    }
}

impl PagedArenaBuffer {
    /// Reserve a demand-paged virtual arena capable of storing up to
    /// `capacity_tokens` rows of `row_bytes` each without eagerly faulting
    /// untouched pages.
    pub fn new(
        device: &crate::nn::Device,
        capacity_tokens: usize,
        row_bytes: usize,
    ) -> Result<Self, GpuError> {
        if capacity_tokens == 0 || row_bytes == 0 {
            return Err(GpuError::Encode(
                "PagedArenaBuffer requires non-zero capacity_tokens and row_bytes".into(),
            ));
        }
        let total_bytes = capacity_tokens
            .checked_mul(row_bytes)
            .ok_or_else(|| GpuError::Encode("PagedArenaBuffer byte size overflow".into()))?;
        let alloc_bytes = total_bytes.max(64);
        // Keep demand-paged virtual arenas excluded from eager `MTLResidencySet`
        // wiring prior to registration so untouched tail pages are never added
        // even when the residency heartbeat is already active.
        let (buffer, demand_paged, os_page_size) =
            crate::darwin_vm::allocate_demand_paged_buffer(device, alloc_bytes, false)?;
        Ok(Self {
            buffer,
            capacity_tokens,
            row_bytes,
            demand_paged,
            os_page_size,
        })
    }

    /// Underlying Metal [`Buffer`] bound by kernels.
    pub fn buffer(&self) -> &Buffer {
        &self.buffer
    }

    /// Mutable reference to the underlying Metal [`Buffer`].
    pub fn buffer_mut(&mut self) -> &mut Buffer {
        &mut self.buffer
    }

    /// Maximum virtual token capacity (stable across the lifetime of the lane).
    pub const fn capacity_tokens(&self) -> usize {
        self.capacity_tokens
    }

    /// Stride in bytes per logical row.
    pub const fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    /// Whether this buffer is backed by a demand-paged anonymous VM arena.
    pub const fn is_demand_paged(&self) -> bool {
        self.demand_paged
    }

    /// Total byte span of the underlying Metal buffer view.
    pub fn len(&self) -> usize {
        self.buffer.len()
    }

    /// Whether the underlying buffer has zero bytes.
    pub fn is_empty(&self) -> bool {
        self.buffer.len() == 0
    }

    /// Read a byte range from the shared buffer.
    pub fn read_range(&self, offset: usize, len: usize) -> Result<Vec<u8>, GpuError> {
        self.buffer.read_range(offset, len)
    }

    /// Write a byte range into the shared buffer.
    pub fn write_range(&mut self, offset: usize, bytes: &[u8]) -> Result<(), GpuError> {
        self.buffer.write_range(offset, bytes)
    }

    /// Advise macOS VM that the page-aligned physical pages strictly within row
    /// range `[start_row .. start_row + row_count)` may be reclaimed without
    /// disturbing neighboring active rows.
    ///
    /// Returns the number of page-aligned bytes advised reusable.
    pub fn advise_release_rows(&self, start_row: usize, row_count: usize) -> usize {
        if !self.demand_paged || row_count == 0 || start_row >= self.capacity_tokens {
            return 0;
        }
        let end_row = start_row
            .saturating_add(row_count)
            .min(self.capacity_tokens);
        let actual_rows = end_row.saturating_sub(start_row);
        if actual_rows == 0 {
            return 0;
        }
        #[cfg(target_os = "macos")]
        {
            let start_bytes = start_row.saturating_mul(self.row_bytes);
            let span_bytes = actual_rows.saturating_mul(self.row_bytes);
            darwin_vm::advise_reusable(
                self.buffer.contents_ptr(),
                start_bytes,
                span_bytes,
                self.os_page_size,
            )
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = actual_rows;
            0
        }
    }
}

/// Owned handle to one physical page slot in a [`KvPagePool`].
///
/// Dropping the last reference automatically returns the slot to the pool's
/// free list. Wrapping `PhysicalPage` inside an `Arc` lets the radix tree and
/// concurrent requests share the same GPU page with zero copies.
pub struct PhysicalPage {
    pool: Arc<KvPagePool>,
    slot: u32,
}

// SAFETY: `KvPagePool`'s Metal buffer uses `MTLStorageModeShared` and stays
// live for the lifetime of `Arc<KvPagePool>`. Each `PhysicalPage` uniquely
// owns its disjoint `[slot * slot_bytes .. (slot + 1) * slot_bytes)` region.
unsafe impl Send for PhysicalPage {}
unsafe impl Sync for PhysicalPage {}

impl fmt::Debug for PhysicalPage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PhysicalPage")
            .field("slot", &self.slot)
            .field("bytes", &self.len())
            .finish()
    }
}

impl PhysicalPage {
    /// Physical slot index written into a request's GPU `page_table`.
    pub const fn slot_id(&self) -> u32 {
        self.slot
    }

    /// Whether this physical page belongs to `pool`.
    pub fn belongs_to(&self, pool: &Arc<KvPagePool>) -> bool {
        Arc::ptr_eq(&self.pool, pool)
    }

    /// Byte length of this physical page slot.
    pub fn len(&self) -> usize {
        self.pool.layout.slot_bytes
    }

    /// Whether this physical page has zero bytes (only if a model has 0 attention layers).
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Zero-copy read-only byte view over this physical page in unified memory.
    ///
    /// Callers must ensure GPU commands writing to this page have completed
    /// before reading (e.g., Cold Tier persistence after prefill completion).
    pub fn as_bytes(&self) -> &[u8] {
        let len = self.len();
        if len == 0 {
            return &[];
        }
        let offset = (self.slot as usize) * len;
        // SAFETY: `slot < capacity_pages`, `buffer.len() >= capacity_pages * len`,
        // and the `Arc<KvPagePool>` keeps the shared Metal buffer alive.
        unsafe { std::slice::from_raw_parts(self.pool.buffer.contents_ptr().add(offset), len) }
    }

    /// Copy raw bytes (e.g., restored from Cold Tier SSD) directly into this
    /// physical page slot in unified memory.
    pub fn write_bytes(&self, bytes: &[u8]) -> Result<(), GpuError> {
        let len = self.len();
        if bytes.len() != len {
            return Err(GpuError::Encode(format!(
                "physical page write length mismatch: expected {len} bytes, got {}",
                bytes.len()
            )));
        }
        if len == 0 {
            return Ok(());
        }
        let offset = (self.slot as usize) * len;
        // SAFETY: disjoint slot owned exclusively before publishing into the radix tree.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                self.pool.buffer.contents_ptr().add(offset),
                len,
            );
        }
        Ok(())
    }

    /// Copy `bytes` into `offset..offset + bytes.len()` within this physical page slot.
    pub fn write_range(&self, offset: usize, bytes: &[u8]) -> Result<(), GpuError> {
        let len = self.len();
        let end = offset
            .checked_add(bytes.len())
            .ok_or_else(|| GpuError::Encode("physical page write_range offset overflow".into()))?;
        if end > len {
            return Err(GpuError::Encode(format!(
                "physical page write_range ({offset}..{end}) exceeds slot size {len}"
            )));
        }
        if bytes.is_empty() {
            return Ok(());
        }
        let dst_offset = (self.slot as usize) * len + offset;
        // SAFETY: disjoint sub-range inside a slot owned exclusively by the caller.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                self.pool.buffer.contents_ptr().add(dst_offset),
                bytes.len(),
            );
        }
        Ok(())
    }

    /// Zero all bytes in this physical page slot.
    pub fn zero(&self) {
        let len = self.len();
        if len == 0 {
            return;
        }
        let offset = (self.slot as usize) * len;
        // SAFETY: disjoint slot owned exclusively by this `PhysicalPage`.
        unsafe {
            std::ptr::write_bytes(self.pool.buffer.contents_ptr().add(offset), 0, len);
        }
    }

    /// Pool that owns this slot.
    pub fn pool(&self) -> &Arc<KvPagePool> {
        &self.pool
    }
}

impl Drop for PhysicalPage {
    fn drop(&mut self) {
        self.pool.release_slot(self.slot);
    }
}

// ---------------------------------------------------------------------------
// Kernel parameter structs (layout-matched with `nn_attn_paged.metal`)
// ---------------------------------------------------------------------------

metal_params! {
    struct PagedKvWriteParams {
        slot_bytes: u64,
        data_offset: u32,
        scale_offset: u32,
        page_size: u32,
        kheads: u32,
        head_dim: u32,
        tokens: u32,
        token_base: u32,
        rotary_dim: u32,
        rotary_angle: u32,
        theta_base: f32,
    }
}

metal_params! {
    struct PagedKvWriteStridedParams {
        slot_bytes: u64,
        data_offset: u32,
        scale_offset: u32,
        page_size: u32,
        kheads: u32,
        head_dim: u32,
        tokens: u32,
        token_base: u32,
        src_row_stride: u32,
        src_col_offset: u32,
        reserved0: u32,
        reserved1: u32,
        reserved2: u32,
    }
}
const _: () =
    assert!(std::mem::size_of::<PagedKvWriteStridedParams>() == 14 * std::mem::size_of::<u32>());

metal_params! {
    struct PagedAttnParams {
        slot_bytes: u64,
        k_offset: u32,
        k_scale_offset: u32,
        v_offset: u32,
        v_scale_offset: u32,
        page_size: u32,
        tokens: u32,
        qheads: u32,
        kheads: u32,
        head_dim: u32,
        offset: u32,
        splits: u32,
        chunk: u32,
        scale: f32,
        _pad: u32,
    }
}

metal_params! {
    struct PagedMultirowAttnParams {
        slot_bytes: u64,
        k_offset: u32,
        k_scale_offset: u32,
        v_offset: u32,
        v_scale_offset: u32,
        page_size: u32,
        qheads_qlen: u32,
        kheads_headdim: u32,
        offset: u32,
        splits: u32,
        chunk: u32,
        rg_rowspadded: u32,
        ds_nsg: u32,
        scale: f32,
        _pad: u32,
    }
}

metal_params! {
    struct PagedBatchQkvWriteParams {
        slot_bytes: u64,
        k_offset: u32,
        k_scale_offset: u32,
        v_offset: u32,
        v_scale_offset: u32,
        page_size: u32,
        page_table_stride: u32,
        num_lanes: u32,
        max_rows: u32,
        qheads: u32,
        kheads: u32,
        head_dim: u32,
        rotary_dim: u32,
        theta_base: f32,
        _pad: u32,
    }
}

metal_params! {
    struct PagedBatchMultirowAttnParams {
        slot_bytes: u64,
        k_offset: u32,
        k_scale_offset: u32,
        v_offset: u32,
        v_scale_offset: u32,
        page_size: u32,
        page_table_stride: u32,
        num_lanes: u32,
        max_splits: u32,
        qheads: u32,
        kheads: u32,
        head_dim: u32,
        row_groups: u32,
        rows_padded: u32,
        ds_nsg: u32,
        scale: f32,
        _pad: u32,
    }
}

metal_params! {
    struct PagedBatchDecodeAttnParams {
        slot_bytes: u64,
        k_offset: u32,
        k_scale_offset: u32,
        v_offset: u32,
        v_scale_offset: u32,
        page_size: u32,
        page_table_stride: u32,
        num_lanes: u32,
        qheads: u32,
        kheads: u32,
        head_dim: u32,
        scale: f32,
        has_gate: u32,
        _pad1: u32,
        _pad2: u32,
    }
}

const _: () = {
    assert!(std::mem::size_of::<PagedKvWriteParams>() == 48);
    assert!(std::mem::size_of::<PagedAttnParams>() == 64);
    assert!(std::mem::size_of::<PagedMultirowAttnParams>() == 64);
    assert!(std::mem::size_of::<PagedBatchQkvWriteParams>() == 64);
    assert!(std::mem::size_of::<PagedBatchMultirowAttnParams>() == 72);
    assert!(std::mem::size_of::<PagedBatchDecodeAttnParams>() == 64);
};

// ---------------------------------------------------------------------------
// Host dispatch encoders
// ---------------------------------------------------------------------------

/// Encode scalar RoPE on keys and store directly into the paged KV pool.
#[allow(clippy::too_many_arguments)]
pub fn encode_rope_k_paged(
    encoder: &Encoder<'_>,
    layout: KvPoolLayout,
    attn_layer: usize,
    k_input: &Buffer,
    k_source_offset: usize,
    pool: &Buffer,
    page_table: &Buffer,
    tokens: usize,
    token_base: usize,
    rotary_dim: usize,
    rotary_angle: usize,
    theta_base: f32,
) -> Result<(), GpuError> {
    encode_rope_k_paged_predicated(
        encoder,
        layout,
        attn_layer,
        k_input,
        k_source_offset,
        pool,
        page_table,
        tokens,
        token_base,
        rotary_dim,
        rotary_angle,
        theta_base,
        None,
    )
}

/// Encode abort-predicated scalar RoPE on keys and store directly into the paged KV pool
/// (`abort_flag != 0` skips all writes).
#[allow(clippy::too_many_arguments)]
pub fn encode_rope_k_paged_predicated(
    encoder: &Encoder<'_>,
    layout: KvPoolLayout,
    attn_layer: usize,
    k_input: &Buffer,
    k_source_offset: usize,
    pool: &Buffer,
    page_table: &Buffer,
    tokens: usize,
    token_base: usize,
    rotary_dim: usize,
    rotary_angle: usize,
    theta_base: f32,
    abort_flag: Option<&Buffer>,
) -> Result<(), GpuError> {
    let abort_buf = if let Some(af) = abort_flag {
        if af.len() < std::mem::size_of::<u32>() {
            return Err(GpuError::Encode(format!(
                "rope_k_paged abort_flag buffer too small ({} < 4 bytes)",
                af.len()
            )));
        }
        af
    } else {
        encoder.device().zero_u32_buffer()
    };
    let params = PagedKvWriteParams {
        slot_bytes: layout.slot_bytes as u64,
        data_offset: layout.k_offset(attn_layer),
        scale_offset: layout.k_scale_offset(attn_layer),
        page_size: layout.page_size as u32,
        kheads: layout.kv_heads as u32,
        head_dim: layout.head_dim as u32,
        tokens: tokens as u32,
        token_base: token_base as u32,
        rotary_dim: rotary_dim as u32,
        rotary_angle: rotary_angle as u32,
        theta_base,
    };
    encoder.bind_at(0, k_input, k_source_offset);
    encoder.bind(1, pool);
    encoder.bind(2, page_table);
    encoder.set_bytes(3, params.as_bytes());
    encoder.bind(4, abort_buf);
    encoder.dispatch_threadgroups(
        layout.format.rope_k_kernel()?,
        tokens,
        layout.kv_heads,
        SIMDGROUP_WIDTH,
    )
}

/// Encode M-RoPE on keys and store directly into the paged KV pool.
#[allow(clippy::too_many_arguments)]
pub fn encode_mrope_k_paged(
    encoder: &Encoder<'_>,
    layout: KvPoolLayout,
    attn_layer: usize,
    k_input: &Buffer,
    positions: &Buffer,
    selector: &Buffer,
    pool: &Buffer,
    page_table: &Buffer,
    tokens: usize,
    token_base: usize,
    rotary_dim: usize,
    theta_base: f32,
) -> Result<(), GpuError> {
    let params = PagedKvWriteParams {
        slot_bytes: layout.slot_bytes as u64,
        data_offset: layout.k_offset(attn_layer),
        scale_offset: layout.k_scale_offset(attn_layer),
        page_size: layout.page_size as u32,
        kheads: layout.kv_heads as u32,
        head_dim: layout.head_dim as u32,
        tokens: tokens as u32,
        token_base: token_base as u32,
        rotary_dim: rotary_dim as u32,
        rotary_angle: token_base as u32,
        theta_base,
    };
    encoder.bind(0, k_input);
    encoder.bind(1, positions);
    encoder.bind(2, selector);
    encoder.bind(3, pool);
    encoder.bind(4, page_table);
    encoder.set_bytes(5, params.as_bytes());
    encoder.dispatch_threadgroups(
        layout.format.mrope_k_kernel()?,
        tokens,
        layout.kv_heads,
        SIMDGROUP_WIDTH,
    )
}

/// Encode value write directly into the paged KV pool.
#[allow(clippy::too_many_arguments)]
pub fn encode_cache_write_v_paged(
    encoder: &Encoder<'_>,
    layout: KvPoolLayout,
    attn_layer: usize,
    v_input: &Buffer,
    v_source_offset: usize,
    pool: &Buffer,
    page_table: &Buffer,
    tokens: usize,
    token_base: usize,
) -> Result<(), GpuError> {
    let params = PagedKvWriteParams {
        slot_bytes: layout.slot_bytes as u64,
        data_offset: layout.v_offset(attn_layer),
        scale_offset: layout.v_scale_offset(attn_layer),
        page_size: layout.page_size as u32,
        kheads: layout.kv_heads as u32,
        head_dim: layout.head_dim as u32,
        tokens: tokens as u32,
        token_base: token_base as u32,
        rotary_dim: 0,
        rotary_angle: 0,
        theta_base: 0.0,
    };
    encoder.bind_at(0, v_input, v_source_offset);
    encoder.bind(1, pool);
    encoder.bind(2, page_table);
    encoder.set_bytes(3, params.as_bytes());
    encoder.dispatch_threadgroups(
        layout.format.write_v_kernel()?,
        tokens,
        layout.kv_heads,
        SIMDGROUP_WIDTH,
    )
}

/// Encode strided value write directly into the paged KV pool (`v_row[src_col_offset..]`,
/// row stride `src_row_stride` elements) for zero-split fused QKVG projections.
#[allow(clippy::too_many_arguments)]
pub fn encode_cache_write_v_paged_strided(
    encoder: &Encoder<'_>,
    layout: KvPoolLayout,
    attn_layer: usize,
    v_input: &Buffer,
    v_source_offset: usize,
    src_row_stride: usize,
    src_col_offset: usize,
    pool: &Buffer,
    page_table: &Buffer,
    tokens: usize,
    token_base: usize,
) -> Result<(), GpuError> {
    encode_cache_write_v_paged_strided_predicated(
        encoder,
        layout,
        attn_layer,
        v_input,
        v_source_offset,
        src_row_stride,
        src_col_offset,
        pool,
        page_table,
        tokens,
        token_base,
        None,
    )
}

/// Encode abort-predicated strided value write directly into the paged KV pool
/// (`abort_flag != 0` skips all writes).
#[allow(clippy::too_many_arguments)]
pub fn encode_cache_write_v_paged_strided_predicated(
    encoder: &Encoder<'_>,
    layout: KvPoolLayout,
    attn_layer: usize,
    v_input: &Buffer,
    v_source_offset: usize,
    src_row_stride: usize,
    src_col_offset: usize,
    pool: &Buffer,
    page_table: &Buffer,
    tokens: usize,
    token_base: usize,
    abort_flag: Option<&Buffer>,
) -> Result<(), GpuError> {
    if tokens == 0 || layout.kv_heads == 0 {
        return Ok(());
    }
    let abort_buf = if let Some(af) = abort_flag {
        if af.len() < std::mem::size_of::<u32>() {
            return Err(GpuError::Encode(format!(
                "cache_write_v_paged_strided abort_flag buffer too small ({} < 4 bytes)",
                af.len()
            )));
        }
        af
    } else {
        encoder.device().zero_u32_buffer()
    };
    let min_stride = layout
        .kv_heads
        .checked_mul(layout.head_dim)
        .and_then(|w| src_col_offset.checked_add(w))
        .ok_or_else(|| GpuError::Encode("cache_write_v_paged_strided stride overflow".into()))?;
    if src_row_stride < min_stride {
        return Err(GpuError::Encode(format!(
            "src_row_stride {src_row_stride} < src_col_offset + kv_heads * head_dim ({min_stride})"
        )));
    }
    let need_elems = (tokens - 1)
        .checked_mul(src_row_stride)
        .and_then(|off| off.checked_add(min_stride))
        .ok_or_else(|| GpuError::Encode("cache_write_v_paged_strided size overflow".into()))?;
    let need_bytes = v_source_offset
        .checked_add(need_elems * std::mem::size_of::<f32>())
        .ok_or_else(|| GpuError::Encode("cache_write_v_paged_strided byte overflow".into()))?;
    if v_input.len() < need_bytes {
        return Err(GpuError::Encode(format!(
            "v_input buffer too small ({} < {need_bytes} bytes)",
            v_input.len()
        )));
    }
    let last_token = token_base.checked_add(tokens - 1).ok_or_else(|| {
        GpuError::Encode("cache_write_v_paged_strided token_base overflow".into())
    })?;
    let max_page = last_token / layout.page_size;
    let need_pages = max_page
        .checked_add(1)
        .and_then(|n| n.checked_mul(std::mem::size_of::<u32>()))
        .ok_or_else(|| {
            GpuError::Encode("cache_write_v_paged_strided page_table overflow".into())
        })?;
    if page_table.len() < need_pages {
        return Err(GpuError::Encode(format!(
            "page_table buffer too small ({} < {need_pages} bytes)",
            page_table.len()
        )));
    }
    let params = PagedKvWriteStridedParams {
        slot_bytes: layout.slot_bytes as u64,
        data_offset: layout.v_offset(attn_layer),
        scale_offset: layout.v_scale_offset(attn_layer),
        page_size: u32::try_from(layout.page_size).map_err(|_| {
            GpuError::Encode("cache_write_v_paged_strided page_size overflow".into())
        })?,
        kheads: u32::try_from(layout.kv_heads).map_err(|_| {
            GpuError::Encode("cache_write_v_paged_strided kv_heads overflow".into())
        })?,
        head_dim: u32::try_from(layout.head_dim).map_err(|_| {
            GpuError::Encode("cache_write_v_paged_strided head_dim overflow".into())
        })?,
        tokens: u32::try_from(tokens)
            .map_err(|_| GpuError::Encode("cache_write_v_paged_strided tokens overflow".into()))?,
        token_base: u32::try_from(token_base).map_err(|_| {
            GpuError::Encode("cache_write_v_paged_strided token_base overflow".into())
        })?,
        src_row_stride: u32::try_from(src_row_stride).map_err(|_| {
            GpuError::Encode("cache_write_v_paged_strided src_row_stride overflow".into())
        })?,
        src_col_offset: u32::try_from(src_col_offset).map_err(|_| {
            GpuError::Encode("cache_write_v_paged_strided src_col_offset overflow".into())
        })?,
        reserved0: 0,
        reserved1: 0,
        reserved2: 0,
    };
    encoder.bind_at(0, v_input, v_source_offset);
    encoder.bind(1, pool);
    encoder.bind(2, page_table);
    encoder.set_bytes(3, params.as_bytes());
    encoder.bind(4, abort_buf);
    encoder.dispatch_threadgroups(
        layout.format.write_v_strided_kernel()?,
        tokens,
        layout.kv_heads,
        SIMDGROUP_WIDTH,
    )
}

/// Encode unsplit causal paged attention.
#[allow(clippy::too_many_arguments)]
pub fn encode_attention_paged(
    encoder: &Encoder<'_>,
    layout: KvPoolLayout,
    attn_layer: usize,
    shape: AttentionShape,
    q: &Buffer,
    pool: &Buffer,
    page_table: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    let params = PagedAttnParams {
        slot_bytes: layout.slot_bytes as u64,
        k_offset: layout.k_offset(attn_layer),
        k_scale_offset: layout.k_scale_offset(attn_layer),
        v_offset: layout.v_offset(attn_layer),
        v_scale_offset: layout.v_scale_offset(attn_layer),
        page_size: layout.page_size as u32,
        tokens: shape.tokens as u32,
        qheads: shape.qheads as u32,
        kheads: shape.kv_heads as u32,
        head_dim: shape.head_dim as u32,
        offset: shape.offset as u32,
        splits: 1,
        chunk: 0,
        scale: shape.scale,
        _pad: 0,
    };
    encoder.bind(0, q);
    encoder.bind(1, pool);
    encoder.bind(2, page_table);
    encoder.bind(3, out);
    encoder.set_bytes(4, params.as_bytes());
    encoder.dispatch_threadgroups(
        layout.format.attention_kernel()?,
        shape.tokens,
        shape.qheads,
        SIMDGROUP_WIDTH,
    )
}

/// Encode GQA tiled prefill paged attention (`head_dim == 256`).
#[allow(clippy::too_many_arguments)]
pub fn encode_attention_gqa_paged(
    encoder: &Encoder<'_>,
    layout: KvPoolLayout,
    attn_layer: usize,
    shape: AttentionShape,
    q: &Buffer,
    pool: &Buffer,
    page_table: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    let repeat = shape.qheads / shape.kv_heads;
    let params = PagedAttnParams {
        slot_bytes: layout.slot_bytes as u64,
        k_offset: layout.k_offset(attn_layer),
        k_scale_offset: layout.k_scale_offset(attn_layer),
        v_offset: layout.v_offset(attn_layer),
        v_scale_offset: layout.v_scale_offset(attn_layer),
        page_size: layout.page_size as u32,
        tokens: shape.tokens as u32,
        qheads: shape.qheads as u32,
        kheads: shape.kv_heads as u32,
        head_dim: shape.head_dim as u32,
        offset: shape.offset as u32,
        splits: 1,
        chunk: 0,
        scale: shape.scale,
        _pad: 0,
    };
    encoder.bind(0, q);
    encoder.bind(1, pool);
    encoder.bind(2, page_table);
    encoder.bind(3, out);
    encoder.set_bytes(4, params.as_bytes());
    encoder.dispatch_threadgroups(
        layout.format.attention_gqa_kernel()?,
        shape.tokens,
        shape.kv_heads,
        repeat * SIMDGROUP_WIDTH,
    )
}

/// Encode online split-KV paged attention (merged afterwards by `encode_attention_combine`).
#[allow(clippy::too_many_arguments)]
pub fn encode_attention_split_online_paged(
    encoder: &Encoder<'_>,
    layout: KvPoolLayout,
    attn_layer: usize,
    shape: AttentionSplitShape,
    q: &Buffer,
    pool: &Buffer,
    page_table: &Buffer,
    partial: &Buffer,
    meta: &Buffer,
) -> Result<(), GpuError> {
    let params = PagedAttnParams {
        slot_bytes: layout.slot_bytes as u64,
        k_offset: layout.k_offset(attn_layer),
        k_scale_offset: layout.k_scale_offset(attn_layer),
        v_offset: layout.v_offset(attn_layer),
        v_scale_offset: layout.v_scale_offset(attn_layer),
        page_size: layout.page_size as u32,
        tokens: shape.tokens as u32,
        qheads: shape.qheads as u32,
        kheads: shape.kv_heads as u32,
        head_dim: shape.head_dim as u32,
        offset: shape.offset as u32,
        splits: shape.splits as u32,
        chunk: shape.chunk as u32,
        scale: shape.scale,
        _pad: 0,
    };
    encoder.bind(0, q);
    encoder.bind(1, pool);
    encoder.bind(2, page_table);
    encoder.bind(3, partial);
    encoder.bind(4, meta);
    encoder.set_bytes(5, params.as_bytes());
    encoder.dispatch_threadgroups(
        layout.format.attention_split_online_kernel()?,
        shape.splits,
        shape.tokens * shape.qheads,
        SIMDGROUP_WIDTH,
    )
}

/// Maximum simdgroups per threadgroup for `attention_multirow_paged`.
const MULTIROW_MAX_SG: usize = 16;

/// Maximum `q_len` served by `attention_multirow_paged`.
pub const MULTIROW_MIN_Q_LEN: usize = 2;
/// Maximum `q_len` served by `attention_multirow_paged`.
pub const MULTIROW_MAX_Q_LEN: usize = 16;

/// Launch geometry and scratch sizing for paged multi-row (`q_len = 2..=16`) attention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagedMultirowPlan {
    pub q_len: usize,
    pub qheads: usize,
    pub kheads: usize,
    pub head_dim: usize,
    pub gqa: usize,
    pub rows: usize,
    pub ds: usize,
    pub per_tg: usize,
    pub nsg: usize,
    pub row_groups: usize,
    pub rows_padded: usize,
    pub splits: usize,
    pub chunk: usize,
}

impl PagedMultirowPlan {
    /// Floats required in the `partial` buffer (`0` when `splits == 1`).
    pub const fn partial_floats(&self) -> usize {
        if self.splits <= 1 {
            0
        } else {
            self.kheads * self.splits * self.rows_padded * self.head_dim
        }
    }

    /// Floats required in the `meta` buffer (`0` when `splits == 1`).
    pub const fn meta_floats(&self) -> usize {
        if self.splits <= 1 {
            0
        } else {
            self.kheads * self.splits * self.rows_padded * 2
        }
    }
}

/// Whether `shape` satisfies the structural bounds for `attention_multirow_paged`.
pub const fn supports_attention_multirow_paged(shape: AttentionShape) -> bool {
    shape.tokens >= MULTIROW_MIN_Q_LEN
        && shape.tokens <= MULTIROW_MAX_Q_LEN
        && shape.head_dim >= 32
        && shape.head_dim <= 256
        && shape.head_dim.is_multiple_of(8)
        && shape.kv_heads > 0
        && shape.qheads > 0
        && shape.qheads.is_multiple_of(shape.kv_heads)
}

/// Compute the launch geometry for paged multi-row attention.
pub fn multirow_attn_plan(
    shape: AttentionShape,
    max_threads_per_tg: usize,
) -> Result<PagedMultirowPlan, GpuError> {
    if !supports_attention_multirow_paged(shape) {
        return Err(GpuError::Encode(format!(
            "unsupported multirow paged attention shape: tokens={} qheads={} kv_heads={} head_dim={}",
            shape.tokens, shape.qheads, shape.kv_heads, shape.head_dim
        )));
    }
    let gqa = shape.qheads / shape.kv_heads;
    let q_len = shape.tokens;
    let rows = gqa * q_len;
    let ds = if shape.head_dim >= 256 { 2 } else { 1 };
    let tiles = rows.div_ceil(8);
    let max_sg = (max_threads_per_tg / SIMDGROUP_WIDTH).clamp(ds, MULTIROW_MAX_SG);
    let max_per_tg = (max_sg / ds).max(1);
    let row_groups = tiles.div_ceil(max_per_tg);
    let per_tg = tiles.div_ceil(row_groups);
    let nsg = per_tg * ds;
    let rows_padded = row_groups * per_tg * 8;

    let visible = shape.offset + q_len;
    let target = if visible <= 4096 { 1024 } else { 512 };
    let max_splits = 64usize;
    let denom = (shape.kv_heads * row_groups).max(1);
    let nb = (visible / 64).clamp(1, (target / denom).clamp(1, max_splits));
    let chunk = visible.div_ceil(nb).div_ceil(16) * 16;
    let splits = visible.div_ceil(chunk).max(1);

    Ok(PagedMultirowPlan {
        q_len,
        qheads: shape.qheads,
        kheads: shape.kv_heads,
        head_dim: shape.head_dim,
        gqa,
        rows,
        ds,
        per_tg,
        nsg,
        row_groups,
        rows_padded,
        splits,
        chunk,
    })
}

/// Encode paged multi-row (`q_len = 2..=16`) MMA attention, including split-K
/// combine when `splits > 1`.
#[allow(clippy::too_many_arguments)]
pub fn encode_attention_multirow_paged(
    encoder: &Encoder<'_>,
    layout: KvPoolLayout,
    attn_layer: usize,
    shape: AttentionShape,
    q: &Buffer,
    pool: &Buffer,
    page_table: &Buffer,
    partial: &Buffer,
    meta: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    let ds = if shape.head_dim >= 256 { 2 } else { 1 };
    let kernel = layout.format.attention_multirow_kernel(ds)?;
    let max_threads = encoder
        .device()
        .max_threads_per_threadgroup(kernel)
        .unwrap_or(512);
    let plan = multirow_attn_plan(shape, max_threads)?;
    if plan.splits > 1
        && (partial.len() < plan.partial_floats() * 4 || meta.len() < plan.meta_floats() * 4)
    {
        return Err(GpuError::Encode(format!(
            "multirow paged attention scratch too small: need ({}, {}) bytes, got ({}, {})",
            plan.partial_floats() * 4,
            plan.meta_floats() * 4,
            partial.len(),
            meta.len(),
        )));
    }

    let params = PagedMultirowAttnParams {
        slot_bytes: layout.slot_bytes as u64,
        k_offset: layout.k_offset(attn_layer),
        k_scale_offset: layout.k_scale_offset(attn_layer),
        v_offset: layout.v_offset(attn_layer),
        v_scale_offset: layout.v_scale_offset(attn_layer),
        page_size: layout.page_size as u32,
        qheads_qlen: ((plan.qheads as u32) << 16) | (plan.q_len as u32),
        kheads_headdim: ((plan.kheads as u32) << 16) | (plan.head_dim as u32),
        offset: shape.offset as u32,
        splits: plan.splits as u32,
        chunk: plan.chunk as u32,
        rg_rowspadded: ((plan.row_groups as u32) << 16) | (plan.rows_padded as u32),
        ds_nsg: ((plan.ds as u32) << 16) | (plan.nsg as u32),
        scale: shape.scale,
        _pad: 0,
    };

    encoder.bind(0, q);
    encoder.bind(1, pool);
    encoder.bind(2, page_table);
    encoder.bind(3, partial);
    encoder.bind(4, meta);
    encoder.bind(5, out);
    encoder.set_bytes(6, params.as_bytes());
    encoder.dispatch_threadgroups2d(
        kernel,
        plan.kheads * plan.row_groups,
        plan.splits,
        plan.nsg * SIMDGROUP_WIDTH,
        1,
    )?;

    if plan.splits > 1 {
        encoder.bind(0, partial);
        encoder.bind(1, meta);
        encoder.bind(2, out);
        encoder.set_bytes(3, params.as_bytes());
        encoder.dispatch_threadgroups2d(
            PAGED_MULTIROW_COMBINE_KERNEL,
            plan.rows,
            plan.kheads,
            plan.head_dim,
            1,
        )?;
    }

    Ok(())
}

/// Per-lane descriptor uploaded once per batched speculative step (`40` `u32` words = `160` bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagedBatchLaneDesc {
    pub row_offset: u32,
    pub rows: u32,
    pub token_base: u32,
    pub rotary_angle: u32,
    pub splits: u32,
    pub chunk: u32,
    pub partial_offset: u32,
    pub meta_offset: u32,
    pub depths: [u32; MULTIROW_MAX_Q_LEN],
    pub ancestor_masks: [u32; MULTIROW_MAX_Q_LEN],
}

impl PagedBatchLaneDesc {
    /// Number of `u32` words in the serialized GPU layout.
    pub const WORDS: usize = 8 + 2 * MULTIROW_MAX_Q_LEN;
    /// Byte size of one serialized lane descriptor (`160` bytes).
    pub const BYTES: usize = Self::WORDS * 4;

    /// Append this descriptor's `u32` words in exact MSL struct order.
    pub fn push_words(&self, dst: &mut Vec<u32>) {
        dst.extend_from_slice(&[
            self.row_offset,
            self.rows,
            self.token_base,
            self.rotary_angle,
            self.splits,
            self.chunk,
            self.partial_offset,
            self.meta_offset,
        ]);
        dst.extend_from_slice(&self.depths);
        dst.extend_from_slice(&self.ancestor_masks);
    }
}

/// Launch parameters for [`encode_rope_qkv_paged_batch_tree`].
#[derive(Debug, Clone, Copy)]
pub struct PagedBatchQkvConfig {
    pub page_table_stride: usize,
    pub num_lanes: usize,
    pub max_rows: usize,
    pub num_q_heads: usize,
    pub rotary_dim: usize,
    pub theta_base: f32,
}

/// Encode fused Q RoPE + paged K RoPE/write + paged V write across all `num_lanes` in one launch.
#[allow(clippy::too_many_arguments)]
pub fn encode_rope_qkv_paged_batch_tree(
    encoder: &Encoder<'_>,
    layout: KvPoolLayout,
    attn_layer: usize,
    cfg: PagedBatchQkvConfig,
    q_in: &Buffer,
    q_out: &Buffer,
    k_in: &Buffer,
    v_in: &Buffer,
    pool: &Buffer,
    page_tables: &Buffer,
    lanes_buf: &Buffer,
) -> Result<(), GpuError> {
    if cfg.num_lanes == 0 || cfg.max_rows == 0 {
        return Ok(());
    }
    let params = PagedBatchQkvWriteParams {
        slot_bytes: layout.slot_bytes as u64,
        k_offset: layout.k_offset(attn_layer),
        k_scale_offset: layout.k_scale_offset(attn_layer),
        v_offset: layout.v_offset(attn_layer),
        v_scale_offset: layout.v_scale_offset(attn_layer),
        page_size: layout.page_size as u32,
        page_table_stride: cfg.page_table_stride as u32,
        num_lanes: cfg.num_lanes as u32,
        max_rows: cfg.max_rows as u32,
        qheads: cfg.num_q_heads as u32,
        kheads: layout.kv_heads as u32,
        head_dim: layout.head_dim as u32,
        rotary_dim: cfg.rotary_dim as u32,
        theta_base: cfg.theta_base,
        _pad: 0,
    };

    encoder.bind(0, q_in);
    encoder.bind(1, q_out);
    encoder.bind(2, k_in);
    encoder.bind(3, v_in);
    encoder.bind(4, pool);
    encoder.bind(5, page_tables);
    encoder.bind(6, lanes_buf);
    encoder.set_bytes(7, params.as_bytes());
    encoder.dispatch_threadgroups2d(
        layout.format.rope_qkv_batch_tree_kernel()?,
        cfg.num_lanes * cfg.max_rows,
        cfg.num_q_heads + 2 * layout.kv_heads,
        SIMDGROUP_WIDTH,
        1,
    )
}

/// Launch parameters for [`encode_attention_multirow_paged_batch_tree`].
#[derive(Debug, Clone, Copy)]
pub struct PagedBatchMultirowConfig {
    pub page_table_stride: usize,
    pub num_lanes: usize,
    pub max_splits: usize,
    pub any_multi_split: bool,
    pub plan: PagedMultirowPlan,
    pub scale: f32,
}

/// Encode batched paged multi-row tree/chain attention across all `num_lanes` in 1–2 launches.
#[allow(clippy::too_many_arguments)]
pub fn encode_attention_multirow_paged_batch_tree(
    encoder: &Encoder<'_>,
    layout: KvPoolLayout,
    attn_layer: usize,
    cfg: PagedBatchMultirowConfig,
    q: &Buffer,
    pool: &Buffer,
    page_tables: &Buffer,
    partial: &Buffer,
    meta: &Buffer,
    out: &Buffer,
    lanes_buf: &Buffer,
) -> Result<(), GpuError> {
    if cfg.num_lanes == 0 || cfg.max_splits == 0 {
        return Ok(());
    }
    let plan = cfg.plan;
    let ds_nsg = ((plan.ds as u32) << 16) | (plan.nsg as u32);
    let params = PagedBatchMultirowAttnParams {
        slot_bytes: layout.slot_bytes as u64,
        k_offset: layout.k_offset(attn_layer),
        k_scale_offset: layout.k_scale_offset(attn_layer),
        v_offset: layout.v_offset(attn_layer),
        v_scale_offset: layout.v_scale_offset(attn_layer),
        page_size: layout.page_size as u32,
        page_table_stride: cfg.page_table_stride as u32,
        num_lanes: cfg.num_lanes as u32,
        max_splits: cfg.max_splits as u32,
        qheads: plan.qheads as u32,
        kheads: plan.kheads as u32,
        head_dim: plan.head_dim as u32,
        row_groups: plan.row_groups as u32,
        rows_padded: plan.rows_padded as u32,
        ds_nsg,
        scale: cfg.scale,
        _pad: 0,
    };

    let kernel = layout
        .format
        .attention_multirow_batch_tree_kernel(plan.ds)
        .ok_or_else(|| {
            GpuError::Encode(
                "KvFormat::HqK4V3 does not use Metal 3 multirow batch tree attention".into(),
            )
        })?;
    encoder.bind(0, q);
    encoder.bind(1, pool);
    encoder.bind(2, page_tables);
    encoder.bind(3, partial);
    encoder.bind(4, meta);
    encoder.bind(5, out);
    encoder.bind(6, lanes_buf);
    encoder.set_bytes(7, params.as_bytes());
    encoder.dispatch_threadgroups2d(
        kernel,
        plan.kheads * plan.row_groups,
        cfg.num_lanes * cfg.max_splits,
        plan.nsg * SIMDGROUP_WIDTH,
        1,
    )?;

    if cfg.any_multi_split {
        encoder.bind(0, partial);
        encoder.bind(1, meta);
        encoder.bind(2, out);
        encoder.bind(3, lanes_buf);
        encoder.set_bytes(4, params.as_bytes());
        encoder.dispatch_threadgroups2d(
            PAGED_MULTIROW_COMBINE_BATCH_KERNEL,
            plan.rows,
            cfg.num_lanes * plan.kheads,
            plan.head_dim,
            1,
        )?;
    }

    Ok(())
}

/// Launch parameters for [`encode_attention_paged_batch_decode`].
#[derive(Debug, Clone, Copy)]
pub struct PagedBatchDecodeConfig {
    pub page_table_stride: usize,
    pub num_lanes: usize,
    pub qheads: usize,
    pub scale: f32,
}

/// Encode fused Q/gate split + Q RoPE + paged K RoPE/write + paged V write
/// across all `num_lanes` in one launch.
#[allow(clippy::too_many_arguments)]
pub fn encode_rope_qgate_kv_paged_batch(
    encoder: &Encoder<'_>,
    layout: KvPoolLayout,
    attn_layer: usize,
    cfg: PagedBatchQkvConfig,
    qg_in: &Buffer,
    q_out: &Buffer,
    gate_out: &Buffer,
    k_in: &Buffer,
    v_in: &Buffer,
    pool: &Buffer,
    page_tables: &Buffer,
    lanes_buf: &Buffer,
) -> Result<(), GpuError> {
    if cfg.num_lanes == 0 || cfg.max_rows == 0 {
        return Ok(());
    }
    let params = PagedBatchQkvWriteParams {
        slot_bytes: layout.slot_bytes as u64,
        k_offset: layout.k_offset(attn_layer),
        k_scale_offset: layout.k_scale_offset(attn_layer),
        v_offset: layout.v_offset(attn_layer),
        v_scale_offset: layout.v_scale_offset(attn_layer),
        page_size: layout.page_size as u32,
        page_table_stride: cfg.page_table_stride as u32,
        num_lanes: cfg.num_lanes as u32,
        max_rows: cfg.max_rows as u32,
        qheads: cfg.num_q_heads as u32,
        kheads: layout.kv_heads as u32,
        head_dim: layout.head_dim as u32,
        rotary_dim: cfg.rotary_dim as u32,
        theta_base: cfg.theta_base,
        _pad: 0,
    };

    encoder.bind(0, qg_in);
    encoder.bind(1, q_out);
    encoder.bind(2, gate_out);
    encoder.bind(3, k_in);
    encoder.bind(4, v_in);
    encoder.bind(5, pool);
    encoder.bind(6, page_tables);
    encoder.bind(7, lanes_buf);
    encoder.set_bytes(8, params.as_bytes());
    let kernel = layout.format.rope_qgate_kv_batch_kernel().ok_or_else(|| {
        GpuError::Encode("KvFormat::HqK4V3 does not use legacy rope_qgate_kv_batch kernel".into())
    })?;
    encoder.dispatch_threadgroups2d(
        kernel,
        cfg.num_lanes * cfg.max_rows,
        cfg.num_q_heads + 2 * layout.kv_heads,
        SIMDGROUP_WIDTH,
        1,
    )
}

/// Encode batched multi-lane single-token causal paged decode attention across
/// all `num_lanes` in one launch, reusing the [`PagedBatchLaneDesc`] buffer
/// populated for [`encode_rope_qkv_paged_batch_tree`] or [`encode_rope_qgate_kv_paged_batch`].
/// When `gate` is `Some`, fuses `out *= sigmoid(gate)` before storing.
#[allow(clippy::too_many_arguments)]
pub fn encode_attention_paged_batch_decode(
    encoder: &Encoder<'_>,
    layout: KvPoolLayout,
    attn_layer: usize,
    cfg: PagedBatchDecodeConfig,
    q: &Buffer,
    pool: &Buffer,
    page_tables: &Buffer,
    out: &Buffer,
    lanes_buf: &Buffer,
    gate: Option<&Buffer>,
) -> Result<(), GpuError> {
    if cfg.num_lanes == 0 || cfg.qheads == 0 {
        return Ok(());
    }
    let has_gate = u32::from(gate.is_some());
    let gate_buf = gate.unwrap_or(q);
    let params = PagedBatchDecodeAttnParams {
        slot_bytes: layout.slot_bytes as u64,
        k_offset: layout.k_offset(attn_layer),
        k_scale_offset: layout.k_scale_offset(attn_layer),
        v_offset: layout.v_offset(attn_layer),
        v_scale_offset: layout.v_scale_offset(attn_layer),
        page_size: layout.page_size as u32,
        page_table_stride: cfg.page_table_stride as u32,
        num_lanes: cfg.num_lanes as u32,
        qheads: cfg.qheads as u32,
        kheads: layout.kv_heads as u32,
        head_dim: layout.head_dim as u32,
        scale: cfg.scale,
        has_gate,
        _pad1: 0,
        _pad2: 0,
    };

    encoder.bind(0, q);
    encoder.bind(1, pool);
    encoder.bind(2, page_tables);
    encoder.bind(3, out);
    encoder.bind(4, lanes_buf);
    encoder.set_bytes(5, params.as_bytes());
    encoder.bind(6, gate_buf);
    let kernel = layout
        .format
        .attention_batch_decode_kernel()
        .ok_or_else(|| {
            GpuError::Encode(
                "KvFormat::HqK4V3 does not use legacy attention_batch_decode kernel".into(),
            )
        })?;
    encoder.dispatch_threadgroups(kernel, cfg.qheads, cfg.num_lanes, SIMDGROUP_WIDTH)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_format_round_trips_strings_and_defaults_to_bf16() {
        assert_eq!(KvFormat::default(), KvFormat::Bf16);
        for fmt in [KvFormat::Fp32, KvFormat::Bf16, KvFormat::Int8] {
            assert_eq!(KvFormat::from_str(fmt.as_str()).unwrap(), fmt);
        }
        assert!(KvFormat::from_str("fp8").is_err());
    }

    #[test]
    fn slot_bytes_match_27b_geometry_for_all_formats() {
        // 27B: 16 attention layers, page_size=32, 4 kv_heads, head_dim=256
        let fp32 = KvPoolLayout::new(KvFormat::Fp32, 16, 32, 4, 256).unwrap();
        let bf16 = KvPoolLayout::new(KvFormat::Bf16, 16, 32, 4, 256).unwrap();
        let int8 = KvPoolLayout::new(KvFormat::Int8, 16, 32, 4, 256).unwrap();

        assert_eq!(fp32.slot_bytes(), 4 * 1024 * 1024); // 4 MiB / 32 tok = 128 KiB/tok
        assert_eq!(bf16.slot_bytes(), 2 * 1024 * 1024); // 2 MiB / 32 tok = 64 KiB/tok
        assert_eq!(int8.slot_bytes(), 16 * 2 * (32 * 4 * 256 + 32 * 4 * 4)); // ~1.016 MiB
        assert_eq!(fp32.slot_bytes() % 64, 0);
        assert_eq!(bf16.slot_bytes() % 64, 0);
        assert_eq!(int8.slot_bytes() % 64, 0);
        assert_eq!(int8.k_scale_offset(0), 32 * 4 * 256);
        assert_eq!(int8.v_offset(0), 32 * 4 * 256 + 32 * 4 * 4);
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn demand_paged_kv_pool_supports_allocate_release_and_reuse() {
        let device = crate::nn::Device::open(&[]).expect("open Metal device");
        // 8 layers * 2 * (32 * 8 * 128 * 2) = 1 MiB per slot; 256 slots = 256 MiB virtual.
        let layout = KvPoolLayout::new(KvFormat::Bf16, 8, 32, 8, 128).unwrap();
        assert_eq!(layout.slot_bytes(), 1024 * 1024);
        let pool = KvPagePool::new(&device, layout, 256).expect("allocate demand-paged pool");
        assert_eq!(pool.total_bytes(), 256 * 1024 * 1024);
        #[cfg(target_os = "macos")]
        assert!(pool.is_demand_paged());

        let page_a = pool.allocate().expect("allocate slot 0");
        let page_b = pool.allocate().expect("allocate slot 1");
        assert_eq!(page_a.slot_id(), 0);
        assert_eq!(page_b.slot_id(), 1);
        let pattern_a = vec![0x5Au8; layout.slot_bytes()];
        let pattern_b = vec![0xA5u8; layout.slot_bytes()];
        page_a.write_bytes(&pattern_a).expect("write slot 0");
        page_b.write_bytes(&pattern_b).expect("write slot 1");
        assert_eq!(page_a.as_bytes(), pattern_a.as_slice());
        assert_eq!(page_b.as_bytes(), pattern_b.as_slice());

        // Dropping slot 0 invokes `madvise(MADV_FREE_REUSABLE)` on slot 0 only;
        // neighbor slot 1 must remain completely intact.
        drop(page_a);
        assert_eq!(page_b.as_bytes(), pattern_b.as_slice());

        // Re-allocating slot 0 and writing a fresh pattern must succeed cleanly.
        let page_a2 = pool.allocate().expect("reallocate slot 0");
        assert_eq!(page_a2.slot_id(), 0);
        let pattern_a2 = vec![0x3Cu8; layout.slot_bytes()];
        page_a2.write_bytes(&pattern_a2).expect("rewrite slot 0");
        assert_eq!(page_a2.as_bytes(), pattern_a2.as_slice());
        assert_eq!(page_b.as_bytes(), pattern_b.as_slice());
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn subpage_slot_kv_pool_release_preserves_neighbors() {
        let device = crate::nn::Device::open(&[]).expect("open Metal device");
        // 1 layer * 2 * (4 * 1 * 32 * 2) = 512 bytes/slot (< 16 KiB OS page).
        let layout = KvPoolLayout::new(KvFormat::Bf16, 1, 4, 1, 32).unwrap();
        assert!(layout.slot_bytes() < 4096);
        let pool = KvPagePool::new(&device, layout, 64).expect("allocate small-slot pool");
        let p0 = pool.allocate().unwrap();
        let p1 = pool.allocate().unwrap();
        let p2 = pool.allocate().unwrap();
        let d0 = vec![0x11u8; layout.slot_bytes()];
        let d1 = vec![0x22u8; layout.slot_bytes()];
        let d2 = vec![0x33u8; layout.slot_bytes()];
        p0.write_bytes(&d0).unwrap();
        p1.write_bytes(&d1).unwrap();
        p2.write_bytes(&d2).unwrap();
        drop(p1);
        assert_eq!(p0.as_bytes(), d0.as_slice());
        assert_eq!(p2.as_bytes(), d2.as_slice());
    }

    #[test]
    fn rope_qgate_kv_and_attention_paged_batch_decode_match_cpu_reference() {
        let Ok(device) = crate::nn::Device::open(PAGED_KV_KERNELS) else {
            return;
        };

        fn apply_rope(v: &[f32], pos: usize, rotary_dim: usize, theta_base: f32) -> Vec<f32> {
            let mut out = v.to_vec();
            let half = rotary_dim / 2;
            for i in 0..half {
                let freq = (pos as f32) * theta_base.powf(-2.0 * (i as f32) / (rotary_dim as f32));
                let (s, c) = freq.sin_cos();
                let a = v[i];
                let b = v[i + half];
                out[i] = a * c - b * s;
                out[i + half] = a * s + b * c;
            }
            out
        }

        let page_size = 4usize;
        let qheads = 4usize;
        let kv_heads = 2usize;
        let theta_base = 10_000.0f32;

        for &head_dim in &[64usize, 128usize, 256usize] {
            for &format in &[KvFormat::Fp32, KvFormat::Bf16, KvFormat::Int8] {
                let layout = KvPoolLayout::new(format, 1, page_size, kv_heads, head_dim).unwrap();
                let pool = KvPagePool::new(&device, layout, 16).unwrap();

                // Two lanes with heterogeneous lengths crossing page boundaries:
                // lane 0 fills positions 0..7 (2 pages), lane 1 fills positions 0..5 (2 pages).
                let lane_lens = [7usize, 5usize];
                let num_lanes = lane_lens.len();
                let pt_stride = 4usize;
                let mut lane_pages: Vec<Vec<PhysicalPage>> = Vec::new();
                let mut pt_host = vec![0u32; num_lanes * pt_stride];
                for (l, &len) in lane_lens.iter().enumerate() {
                    let npages = len.div_ceil(page_size);
                    let mut pages = Vec::with_capacity(npages);
                    for p in 0..npages {
                        let pg = pool.allocate().unwrap();
                        pt_host[l * pt_stride + p] = pg.slot_id();
                        pages.push(pg);
                    }
                    lane_pages.push(pages);
                }
                let pt_bytes: Vec<u8> = pt_host.iter().flat_map(|v| v.to_le_bytes()).collect();
                let pt_buf = device.buffer_from_bytes(&pt_bytes).unwrap();

                let mut k_hist: Vec<Vec<Vec<Vec<f32>>>> = vec![Vec::new(); num_lanes];
                let mut v_hist: Vec<Vec<Vec<Vec<f32>>>> = vec![Vec::new(); num_lanes];
                let mut last_q_ref = vec![0.0f32; num_lanes * qheads * head_dim];
                let mut last_g_ref = vec![0.0f32; num_lanes * qheads * head_dim];

                let mut qg_buf = device
                    .buffer(num_lanes * qheads * head_dim * 2 * 4)
                    .unwrap();
                let mut q_buf = device.buffer(num_lanes * qheads * head_dim * 4).unwrap();
                let mut g_buf = device.buffer(num_lanes * qheads * head_dim * 4).unwrap();
                let mut k_buf = device.buffer(num_lanes * kv_heads * head_dim * 4).unwrap();
                let mut v_buf = device.buffer(num_lanes * kv_heads * head_dim * 4).unwrap();
                let out_gated = device.buffer(num_lanes * qheads * head_dim * 4).unwrap();
                let out_plain = device.buffer(num_lanes * qheads * head_dim * 4).unwrap();
                let mut lanes_buf = device
                    .buffer(num_lanes * PagedBatchLaneDesc::BYTES)
                    .unwrap();

                let max_steps = *lane_lens.iter().max().unwrap();
                for step in 0..max_steps {
                    let mut qg_host = vec![0.0f32; num_lanes * qheads * head_dim * 2];
                    let mut k_host = vec![0.0f32; num_lanes * kv_heads * head_dim];
                    let mut v_host = vec![0.0f32; num_lanes * kv_heads * head_dim];
                    let mut desc_words = Vec::with_capacity(num_lanes * PagedBatchLaneDesc::WORDS);

                    for (l, &len) in lane_lens.iter().enumerate() {
                        let active = step < len;
                        PagedBatchLaneDesc {
                            row_offset: l as u32,
                            rows: u32::from(active),
                            token_base: step as u32,
                            rotary_angle: step as u32,
                            splits: 1,
                            chunk: 0,
                            partial_offset: 0,
                            meta_offset: 0,
                            depths: [0u32; MULTIROW_MAX_Q_LEN],
                            ancestor_masks: [0u32; MULTIROW_MAX_Q_LEN],
                        }
                        .push_words(&mut desc_words);
                        if !active {
                            continue;
                        }
                        for h in 0..qheads {
                            let base = (l * qheads + h) * head_dim;
                            let mut q_raw = vec![0.0f32; head_dim];
                            for d in 0..head_dim {
                                let qv = (((l * 53 + step * 19 + h * 11 + d * 7) % 61) as f32)
                                    * 0.03
                                    - 0.9;
                                let gv = (((l * 41 + step * 13 + h * 17 + d * 5) % 47) as f32)
                                    * 0.04
                                    - 0.9;
                                q_raw[d] = qv;
                                qg_host[base * 2 + d] = qv;
                                qg_host[base * 2 + head_dim + d] = gv;
                                if step + 1 == len {
                                    last_g_ref[base + d] = gv;
                                }
                            }
                            if step + 1 == len {
                                let qr = apply_rope(&q_raw, step, head_dim, theta_base);
                                last_q_ref[base..base + head_dim].copy_from_slice(&qr);
                            }
                        }
                        let mut k_step_heads = Vec::with_capacity(kv_heads);
                        let mut v_step_heads = Vec::with_capacity(kv_heads);
                        for h in 0..kv_heads {
                            let base = (l * kv_heads + h) * head_dim;
                            let mut k_raw = vec![0.0f32; head_dim];
                            let mut v_raw = vec![0.0f32; head_dim];
                            for d in 0..head_dim {
                                let kv = (((l * 37 + step * 23 + h * 13 + d * 3) % 59) as f32)
                                    * 0.03
                                    - 0.85;
                                let vv = (((l * 29 + step * 17 + h * 7 + d * 11) % 53) as f32)
                                    * 0.03
                                    - 0.75;
                                k_raw[d] = kv;
                                v_raw[d] = vv;
                                k_host[base + d] = kv;
                                v_host[base + d] = vv;
                            }
                            k_step_heads.push(apply_rope(&k_raw, step, head_dim, theta_base));
                            v_step_heads.push(v_raw);
                        }
                        k_hist[l].push(k_step_heads);
                        v_hist[l].push(v_step_heads);
                    }

                    let qg_bytes: Vec<u8> = qg_host.iter().flat_map(|v| v.to_le_bytes()).collect();
                    let k_bytes: Vec<u8> = k_host.iter().flat_map(|v| v.to_le_bytes()).collect();
                    let v_bytes: Vec<u8> = v_host.iter().flat_map(|v| v.to_le_bytes()).collect();
                    let desc_bytes: Vec<u8> =
                        desc_words.iter().flat_map(|w| w.to_le_bytes()).collect();
                    qg_buf.write_range(0, &qg_bytes).unwrap();
                    k_buf.write_range(0, &k_bytes).unwrap();
                    v_buf.write_range(0, &v_bytes).unwrap();
                    lanes_buf.write_range(0, &desc_bytes).unwrap();

                    let enc = device.encode().unwrap();
                    encode_rope_qgate_kv_paged_batch(
                        &enc,
                        layout,
                        0,
                        PagedBatchQkvConfig {
                            page_table_stride: pt_stride,
                            num_lanes,
                            max_rows: 1,
                            num_q_heads: qheads,
                            rotary_dim: head_dim,
                            theta_base,
                        },
                        &qg_buf,
                        &q_buf,
                        &g_buf,
                        &k_buf,
                        &v_buf,
                        pool.buffer(),
                        &pt_buf,
                        &lanes_buf,
                    )
                    .unwrap();
                    enc.finish().unwrap();
                }

                // Write final Q & gate for all lanes and launch batched decode attention
                // (both plain and gated) in one command buffer.
                let q_bytes: Vec<u8> = last_q_ref.iter().flat_map(|v| v.to_le_bytes()).collect();
                let g_bytes: Vec<u8> = last_g_ref.iter().flat_map(|v| v.to_le_bytes()).collect();
                q_buf.write_range(0, &q_bytes).unwrap();
                g_buf.write_range(0, &g_bytes).unwrap();
                let mut final_desc_words =
                    Vec::with_capacity(num_lanes * PagedBatchLaneDesc::WORDS);
                for (l, &len) in lane_lens.iter().enumerate() {
                    PagedBatchLaneDesc {
                        row_offset: l as u32,
                        rows: 1,
                        token_base: (len - 1) as u32,
                        rotary_angle: (len - 1) as u32,
                        splits: 1,
                        chunk: 0,
                        partial_offset: 0,
                        meta_offset: 0,
                        depths: [0u32; MULTIROW_MAX_Q_LEN],
                        ancestor_masks: [0u32; MULTIROW_MAX_Q_LEN],
                    }
                    .push_words(&mut final_desc_words);
                }
                let final_desc_bytes: Vec<u8> = final_desc_words
                    .iter()
                    .flat_map(|w| w.to_le_bytes())
                    .collect();
                lanes_buf.write_range(0, &final_desc_bytes).unwrap();

                let scale = 1.0f32 / (head_dim as f32).sqrt();
                let cfg = PagedBatchDecodeConfig {
                    page_table_stride: pt_stride,
                    num_lanes,
                    qheads,
                    scale,
                };
                let enc = device.encode().unwrap();
                encode_attention_paged_batch_decode(
                    &enc,
                    layout,
                    0,
                    cfg,
                    &q_buf,
                    pool.buffer(),
                    &pt_buf,
                    &out_plain,
                    &lanes_buf,
                    None,
                )
                .unwrap();
                encode_attention_paged_batch_decode(
                    &enc,
                    layout,
                    0,
                    cfg,
                    &q_buf,
                    pool.buffer(),
                    &pt_buf,
                    &out_gated,
                    &lanes_buf,
                    Some(&g_buf),
                )
                .unwrap();
                enc.finish().unwrap();

                let got_plain = out_plain.read_f32().unwrap();
                let got_gated = out_gated.read_f32().unwrap();
                let tol = match format {
                    KvFormat::Fp32 => 2.0e-4f32,
                    KvFormat::Bf16 => 6.0e-3f32,
                    KvFormat::Int8 | KvFormat::HqK4V3 => 2.0e-2f32,
                };
                let repeat = qheads / kv_heads;
                for (l, &len) in lane_lens.iter().enumerate() {
                    for h in 0..qheads {
                        let kvh = h / repeat;
                        let q_base = (l * qheads + h) * head_dim;
                        let qv = &last_q_ref[q_base..q_base + head_dim];
                        let gv = &last_g_ref[q_base..q_base + head_dim];
                        let mut scores = Vec::with_capacity(len);
                        let mut max_s = f32::NEG_INFINITY;
                        for k_step in k_hist[l].iter().take(len) {
                            let dot: f64 = qv
                                .iter()
                                .zip(&k_step[kvh])
                                .map(|(&a, &b)| (a as f64) * (b as f64))
                                .sum();
                            let s = (dot as f32) * scale;
                            max_s = max_s.max(s);
                            scores.push(s);
                        }
                        let exps: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
                        let sum_e: f32 = exps.iter().sum();
                        for d in 0..head_dim {
                            let mut acc = 0.0f64;
                            for (pos, &e) in exps.iter().enumerate() {
                                acc += ((e / sum_e) as f64) * (v_hist[l][pos][kvh][d] as f64);
                            }
                            let exp_plain = acc as f32;
                            let sig = 1.0f32 / (1.0f32 + (-gv[d]).exp());
                            let exp_gated = exp_plain * sig;
                            assert!(
                                (got_plain[q_base + d] - exp_plain).abs() < tol,
                                "attention_paged_batch_decode plain mismatch (hd={head_dim}, fmt={format:?}, lane={l}, h={h}, d={d}): got={} ref={exp_plain}",
                                got_plain[q_base + d]
                            );
                            assert!(
                                (got_gated[q_base + d] - exp_gated).abs() < tol,
                                "attention_paged_batch_decode gated mismatch (hd={head_dim}, fmt={format:?}, lane={l}, h={h}, d={d}): got={} ref={exp_gated}",
                                got_gated[q_base + d]
                            );
                        }
                    }
                }
                drop(lane_pages);
            }
        }
    }

    #[test]
    fn paged_arena_pool_grows_linearly_past_65k_and_recycles_across_lanes() {
        let pool = PagedArenaPool::new(DEFAULT_PAGED_ARENA_PAGE_TOKENS, Some(128))
            .expect("create bounded paged arena pool");
        let mut lane_a = pool.acquire_lease();
        let mut lane_b = pool.acquire_lease();

        // Grow lane A up to 65,536 tokens (64 fixed pages), then cross 65K -> 65,537:
        // must acquire ONLY 1 page (+1024 tokens), never doubling to 128 pages!
        assert_eq!(lane_a.ensure_tokens(65_536).unwrap(), 64);
        assert_eq!(lane_a.committed_pages(), 64);
        assert_eq!(lane_a.committed_tokens(), 65_536);

        assert_eq!(lane_a.ensure_tokens(65_537).unwrap(), 1);
        assert_eq!(lane_a.committed_pages(), 65);
        assert_eq!(lane_a.committed_tokens(), 66_560);

        // Pool exhaustion refusal must leave existing state intact.
        assert!(lane_b
            .ensure_tokens(64 * DEFAULT_PAGED_ARENA_PAGE_TOKENS)
            .is_err());
        assert_eq!(lane_b.committed_pages(), 0);
        assert_eq!(pool.stats().used_pages, 65);

        // Shrinking lane A returns freed pages immediately for lane B to recycle.
        let (start_rel, count_rel) = lane_a.release_above_tokens(1024);
        assert_eq!(start_rel, 1024);
        assert_eq!(count_rel, 64 * DEFAULT_PAGED_ARENA_PAGE_TOKENS);
        assert_eq!(lane_a.committed_pages(), 1);
        assert_eq!(pool.stats().used_pages, 1);
        assert_eq!(pool.stats().free_pages, 64);

        assert_eq!(
            lane_b
                .ensure_tokens(64 * DEFAULT_PAGED_ARENA_PAGE_TOKENS)
                .unwrap(),
            64
        );
        let st = pool.stats();
        assert_eq!(st.used_pages, 65);
        assert_eq!(st.free_pages, 0);
        assert_eq!(st.total_minted_pages, 65);
        assert_eq!(st.recycled_allocations, 64);

        // Dropping both leases returns all pages to the pool free list.
        drop(lane_a);
        drop(lane_b);
        let final_st = pool.stats();
        assert_eq!(final_st.used_pages, 0);
        assert_eq!(final_st.free_pages, 65);
        assert_eq!(final_st.peak_used_pages, 65);
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn paged_arena_buffer_demand_pages_and_advise_release_preserves_active_prefix() {
        let device = crate::nn::Device::open(&[]).expect("open Metal device");
        // Simulate 131,072-token QSA Int8 K cache row stride (576 B/tok -> 75.5 MiB virtual).
        let capacity_tokens = 131_072usize;
        let row_bytes = 576usize;
        let mut arena = PagedArenaBuffer::new(&device, capacity_tokens, row_bytes)
            .expect("create 131K paged arena buffer");
        assert_eq!(arena.capacity_tokens(), capacity_tokens);
        assert_eq!(arena.row_bytes(), row_bytes);
        #[cfg(target_os = "macos")]
        assert!(arena.is_demand_paged());

        // Write page 0 (rows 0..1024) and page 64 (rows 65536..66560) directly without reallocation.
        let page_bytes = DEFAULT_PAGED_ARENA_PAGE_TOKENS * row_bytes;
        let pat_prefix = vec![0x42u8; page_bytes];
        let pat_tail = vec![0x99u8; page_bytes];
        arena.write_range(0, &pat_prefix).expect("write page 0");
        arena
            .write_range(65_536 * row_bytes, &pat_tail)
            .expect("write page 64 past 65K boundary");

        assert_eq!(arena.read_range(0, page_bytes).unwrap(), pat_prefix);
        assert_eq!(
            arena.read_range(65_536 * row_bytes, page_bytes).unwrap(),
            pat_tail
        );

        // Advising release of rows 1024..66560 must reclaim aligned tail bytes while
        // keeping active prefix rows 0..1024 intact.
        let advised = arena.advise_release_rows(1024, 65_536);
        #[cfg(target_os = "macos")]
        assert!(advised > 0, "expected aligned bytes advised reusable");
        assert_eq!(arena.read_range(0, page_bytes).unwrap(), pat_prefix);

        // Excluded demand-paged arenas (created both before and after heartbeat
        // activation) must NOT be wired into the unattached residency set.
        if device.supports_residency_sets() {
            assert!(device
                .start_unattached_residency_heartbeat()
                .expect("start residency heartbeat"));
            assert_eq!(
                device.unattached_residency_allocation_count(),
                0,
                "pre-existing demand-paged arena must stay excluded from residency wiring"
            );
            let arena_after =
                PagedArenaBuffer::new(&device, 131_072, row_bytes).expect("post-start arena");
            assert_eq!(
                device.unattached_residency_allocation_count(),
                0,
                "post-activation demand-paged arena must never join active residency set"
            );
            drop(arena_after);
        }
    }

    #[test]
    fn kv_pool_predicated_writes_skip_when_abort_nonzero() {
        let Ok(device) = crate::nn::Device::open(PAGED_KV_KERNELS) else {
            return;
        };
        let layout = KvPoolLayout::new(KvFormat::Bf16, 2, 64, 16, 1).unwrap();
        let pool_sentinel = vec![0xA5u8; layout.slot_bytes * 2];
        let pool = device.buffer_from_bytes(&pool_sentinel).unwrap();
        let page_table = device
            .buffer_from_bytes(
                &[0u32, 1]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let k_in = device
            .buffer_from_bytes(
                &vec![1.0f32; layout.kv_heads * layout.head_dim]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let v_in = device
            .buffer_from_bytes(
                &vec![2.0f32; layout.kv_heads * layout.head_dim]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let abort_on = device.buffer_from_bytes(&2u32.to_le_bytes()).unwrap();

        let enc = device.encode().unwrap();
        encode_rope_k_paged_predicated(
            &enc,
            layout,
            0,
            &k_in,
            0,
            &pool,
            &page_table,
            1,
            0,
            layout.head_dim,
            0,
            10_000.0,
            Some(&abort_on),
        )
        .unwrap();
        encode_cache_write_v_paged_strided_predicated(
            &enc,
            layout,
            0,
            &v_in,
            0,
            layout.kv_heads * layout.head_dim,
            0,
            &pool,
            &page_table,
            1,
            0,
            Some(&abort_on),
        )
        .unwrap();
        enc.finish().unwrap();
        assert_eq!(pool.read_bytes(), pool_sentinel);
    }

    #[test]
    fn hqk4v3_kv_format_layout_parsing_and_namespace_tag() {
        assert_eq!("hqk4v3".parse::<KvFormat>().unwrap(), KvFormat::HqK4V3);
        assert_eq!("HQK4V3".parse::<KvFormat>().unwrap(), KvFormat::HqK4V3);
        assert_eq!(KvFormat::HqK4V3.as_str(), "hqk4v3");
        assert!(KvFormat::HqK4V3.k_scale_bytes() > 0 && KvFormat::HqK4V3.v_scale_bytes() > 0);
        assert!(!KvFormat::HqK4V3.is_wide_float());
        assert_eq!(KvFormat::HqK4V3.scalar_element_bytes(), None);

        let tag = KvFormat::HqK4V3.cache_namespace_tag();
        assert!(
            tag.starts_with("hqk4v3:full_h_so2_haar:v1:"),
            "unexpected namespace tag: {tag}"
        );
        assert_eq!(KvFormat::Bf16.cache_namespace_tag(), "bf16");
        assert_eq!(KvFormat::Int8.cache_namespace_tag(), "int8");
        assert_eq!(KvFormat::Fp32.cache_namespace_tag(), "fp32");

        // Exact per-token per-head geometry:
        // hd=256: K4=128 B, V3=96 B, K_scale=2 B, V_scale=2 B => 228 B/tok/head
        assert_eq!(KvFormat::HqK4V3.k_row_bytes(256), 128);
        assert_eq!(KvFormat::HqK4V3.v_row_bytes(256), 96);
        assert_eq!(KvFormat::HqK4V3.k_scale_bytes(), 2);
        assert_eq!(KvFormat::HqK4V3.v_scale_bytes(), 2);
        assert_eq!(KvFormat::HqK4V3.bytes_per_token_per_head(256), 228);
        // hd=128: K4=64 B, V3=48 B, K_scale=2 B, V_scale=2 B => 116 B/tok/head
        assert_eq!(KvFormat::HqK4V3.k_row_bytes(128), 64);
        assert_eq!(KvFormat::HqK4V3.v_row_bytes(128), 48);
        assert_eq!(KvFormat::HqK4V3.bytes_per_token_per_head(128), 116);

        // Single-layer slot sizes (page_size=32):
        // K_data -> K_scales -> V_data -> V_scales (each 64-byte aligned).
        // 32 * 4 * 228 = 29,184 B (hd=256, kv_heads=4)
        let l256 = KvPoolLayout::new(KvFormat::HqK4V3, 1, 32, 4, 256).unwrap();
        assert_eq!(l256.slot_bytes(), 29_184);
        assert_eq!(l256.k_offset(0), 0);
        assert_eq!(l256.k_scale_offset(0), 32 * 4 * 128);
        assert_eq!(l256.v_offset(0), 32 * 4 * (128 + 2));
        assert_eq!(l256.v_scale_offset(0), 32 * 4 * (128 + 2 + 96));

        // 32 * 8 * 116 = 29,696 B (hd=128, kv_heads=8)
        let l128 = KvPoolLayout::new(KvFormat::HqK4V3, 1, 32, 8, 128).unwrap();
        assert_eq!(l128.slot_bytes(), 29_696);

        // Unsupported geometries must fail loudly.
        assert!(KvPoolLayout::new(KvFormat::HqK4V3, 1, 32, 4, 64).is_err());
        assert!(KvPoolLayout::new(KvFormat::HqK4V3, 1, 24, 4, 256).is_err());
    }
}
