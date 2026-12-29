//! The prefix cache's view of this model's running state.
//!
//! Two tracks, two shapes, one rule: every length and every offset in here is
//! derived from the buffers the model actually allocated, and every payload is
//! validated against those lengths before a byte of it is written back.
//!
//! The key-value track is one flat buffer per attention layer of `context *
//! num_key_value_heads * head_dim * 4` bytes, written at `position` and read
//! over `[0, position]`. A stored page is therefore a **byte range** of that
//! buffer rather than a separate allocation, and this module is the only place
//! that knows where a page starts and how long it is.
//!
//! The gated-delta track is two whole buffers per gated-delta layer, advanced
//! exactly one token per `forward`. There is no chunk loop in the model, so a
//! snapshot's depth is a token count and nothing else. Every layer's tensors are
//! concatenated in layer order into the two blobs the cache carries, and split
//! back out on restore; a blob that does not divide into exactly the shapes this
//! model allocated is refused by name rather than misread.
//!
//! # Rolling back a block
//!
//! [`crate::Model::forward_block`] advances the gated-delta state once per row,
//! so a rejected block leaves that state describing the whole block. These two
//! functions are the only way to put it back, and the order is fixed:
//!
//! 1. [`capture_gated_delta`] before the block's forward.
//! 2. [`restore_gated_delta`] after the block is refused, before anything else.
//! 3. [`crate::Model::rewind`] to the position the block **started** at.
//! 4. Ordinary [`crate::Model::forward`] calls to replay the surviving rows.
//!
//! Step 3 goes to the block's start, not to the point the block got to. If the
//! block began at `start` and `k` rows survive, the position after step 4 is
//! `start + k`, which is the position the engine should keep. Rewinding to
//! `start + k` and then replaying `k` rows would land at `start + 2k`, which
//! claims history the engine does not have; the two errors are easy to make
//! because both readings sound like "rewind to where we are going to resume
//! from", and only one of them is.
//!
//! The restore has to come first because the position is only a counter: nothing
//! about rewinding it touches these buffers, so a rewind before a restore would
//! leave the model claiming a shallower history than its state holds. The
//! key-value track needs no step in this list — its rows are addressed by
//! absolute position, so a lower position stops referencing what the block wrote
//! past the accepted point and the next write overwrites those rows.

use std::sync::Arc;

use metal::kv_pool::{KvFormat, KvPoolLayout, PhysicalPage};
use metal::nn::GpuError;

use crate::config::TextConfig;
use crate::model::Model;
use crate::state_codec::{
    cached_recurrent_layer_bytes, encode_recurrent_layer, recurrent_elements_per_layer,
    CachedStateFormat,
};

/// Why a stored page or snapshot could not be moved.
#[derive(Debug)]
pub enum StateError {
    /// A page payload was not the length this layout's page must be.
    PageLength {
        page_index: usize,
        wanted: usize,
        found: usize,
    },
    /// A page index reached past the pages this layout can hold.
    PageIndexOutOfRange { page_index: usize, pages: usize },
    /// A page would have covered tokens past the context this model holds.
    PageBeyondContext {
        page_index: usize,
        page_size: usize,
        context: usize,
    },
    /// The gated-delta snapshot did not carry the bytes these shapes need.
    SnapshotShape {
        part: &'static str,
        layer: usize,
        wanted: usize,
        found: usize,
    },
    /// The model holds no gated-delta layer, so there is nothing to snapshot.
    NoGatedDeltaLayer,
    /// The page size this layout was built with is zero.
    ZeroPageSize,
    /// The cached GDN state format does not support this layer geometry.
    UnsupportedCachedStateFormat { elements: usize },
    /// A device transfer failed.
    Device(GpuError),
}

impl std::fmt::Display for StateError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::PageLength {
                page_index,
                wanted,
                found,
            } => write!(
                formatter,
                "page {page_index} should hold {wanted} bytes for this layout but holds {found}"
            ),
            Self::PageIndexOutOfRange { page_index, pages } => write!(
                formatter,
                "page {page_index} is past the {pages} pages this layout holds"
            ),
            Self::PageBeyondContext {
                page_index,
                page_size,
                context,
            } => write!(
                formatter,
                "page {page_index} covers tokens {}..{} but the context holds {context} tokens",
                page_index * page_size,
                page_index * page_size + page_size
            ),
            Self::SnapshotShape {
                part,
                layer,
                wanted,
                found,
            } => write!(
                formatter,
                "the {part} tensor of gated-delta layer {layer} should hold {wanted} bytes but holds {found}"
            ),
            Self::NoGatedDeltaLayer => {
                formatter.write_str("this model has no gated-delta layer to snapshot")
            }
            Self::ZeroPageSize => formatter.write_str("the page size must be at least one token"),
            Self::UnsupportedCachedStateFormat { elements } => write!(
                formatter,
                "cached int8 state format requires a recurrent layer element count divisible by 32, got {elements}"
            ),
            Self::Device(error) => write!(formatter, "a device transfer failed: {error}"),
        }
    }
}

impl std::error::Error for StateError {}

impl From<GpuError> for StateError {
    fn from(error: GpuError) -> Self {
        Self::Device(error)
    }
}

/// The byte layout of one stored page and one gated-delta snapshot.
///
/// The layout is built from the configuration the model was opened with, so it
/// describes the buffers that exist rather than a shape the caller asserted. It
/// carries every number the transfers need and nothing else; the tokens
/// themselves belong to the cache, not to this module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StateLayout {
    attention_layers: Vec<usize>,
    delta_layers: Vec<usize>,
    kv_format: KvFormat,
    cached_state_format: CachedStateFormat,
    kv_row_bytes: usize,
    page_bytes: usize,
    conv_bytes: usize,
    recurrent_bytes: usize,
    recurrent_elements_per_layer: usize,
    context: usize,
    page_size: usize,
    kinds: String,
}

impl StateLayout {
    /// Build the layout this configuration and context will produce (FP32 KV,
    /// exact dormant GDN format).
    ///
    /// `page_size` is in tokens and must be at least one.
    pub fn new(text: &TextConfig, context: usize, page_size: usize) -> Result<Self, StateError> {
        Self::new_with_formats(
            text,
            context,
            page_size,
            KvFormat::Fp32,
            CachedStateFormat::Exact,
        )
    }

    /// Build the layout for a specific [`KvFormat`] (`fp32`, `bf16`, or `int8`)
    /// and exact dormant GDN format.
    pub fn new_with_format(
        text: &TextConfig,
        context: usize,
        page_size: usize,
        kv_format: KvFormat,
    ) -> Result<Self, StateError> {
        Self::new_with_formats(
            text,
            context,
            page_size,
            kv_format,
            CachedStateFormat::Exact,
        )
    }

    /// Build the layout for explicit [`KvFormat`] and [`CachedStateFormat`].
    pub fn new_with_formats(
        text: &TextConfig,
        context: usize,
        page_size: usize,
        kv_format: KvFormat,
        cached_state_format: CachedStateFormat,
    ) -> Result<Self, StateError> {
        if page_size == 0 {
            return Err(StateError::ZeroPageSize);
        }

        let mut attention_layers = Vec::new();
        let mut delta_layers = Vec::new();
        let mut kinds = String::with_capacity(text.num_hidden_layers);
        for index in 0..text.num_hidden_layers {
            if text.is_linear_layer(index) {
                delta_layers.push(index);
                kinds.push('d');
            } else {
                attention_layers.push(index);
                kinds.push('a');
            }
        }

        let kv_row_bytes = text.num_key_value_heads * kv_format.k_row_bytes(text.head_dim);
        let page_bytes = KvPoolLayout::new(
            kv_format,
            attention_layers.len(),
            page_size,
            text.num_key_value_heads,
            text.head_dim,
        )
        .map_err(StateError::Device)?
        .slot_bytes();

        let recurrent_bytes = cached_recurrent_layer_bytes(text, cached_state_format)?;
        let recurrent_elements_per_layer = recurrent_elements_per_layer(text);

        Ok(Self {
            attention_layers,
            delta_layers,
            kv_format,
            cached_state_format,
            kv_row_bytes,
            page_bytes,
            conv_bytes: (text.linear_conv_kernel_dim - 1)
                * text.conv_dim()
                * std::mem::size_of::<f32>(),
            recurrent_bytes,
            recurrent_elements_per_layer,
            context,
            page_size,
            kinds,
        })
    }

    /// KV storage format this layout describes.
    pub fn kv_format(&self) -> KvFormat {
        self.kv_format
    }

    /// Dormant GDN recurrent snapshot format this layout describes.
    pub fn cached_state_format(&self) -> CachedStateFormat {
        self.cached_state_format
    }

    /// Number of `f32` elements in one gated-delta layer's live recurrent
    /// tensor.
    pub fn recurrent_elements_per_layer(&self) -> usize {
        self.recurrent_elements_per_layer
    }

    /// Byte size of one gated-delta layer's dormant recurrent snapshot.
    pub fn recurrent_layer_bytes(&self) -> usize {
        self.recurrent_bytes
    }

    /// The full-attention layer indices, ascending.
    pub fn attention_layers(&self) -> &[usize] {
        &self.attention_layers
    }

    /// The gated-delta layer indices, ascending.
    pub fn delta_layers(&self) -> &[usize] {
        &self.delta_layers
    }

    /// Tokens per stored page.
    pub fn page_size(&self) -> usize {
        self.page_size
    }

    /// How many tokens this model can hold.
    pub fn context(&self) -> usize {
        self.context
    }

    /// How many whole pages fit in the context.
    pub fn pages(&self) -> usize {
        self.context / self.page_size
    }

    /// How many bytes one page holds across every full-attention layer.
    ///
    /// Every layer's keys and then its values, in layer order, with each layer
    /// contributing `page_size` token rows. The order is the restore order, so a
    /// page is self-describing about where its parts go.
    pub fn page_bytes(&self) -> usize {
        self.page_bytes
    }

    /// How many bytes a complete gated-delta snapshot holds.
    ///
    /// Both tensors of every gated-delta layer: the convolution state and the
    /// recurrent state.
    pub fn snapshot_bytes(&self) -> usize {
        self.delta_layers.len() * (self.conv_bytes + self.recurrent_bytes)
    }

    /// How many bytes the convolution blob of one snapshot holds.
    pub fn convolution_bytes(&self) -> usize {
        self.delta_layers.len() * self.conv_bytes
    }

    /// How many bytes the recurrent blob of one snapshot holds.
    pub fn recurrent_bytes(&self) -> usize {
        self.delta_layers.len() * self.recurrent_bytes
    }

    /// The first token page `page_index` covers.
    fn page_start(&self, page_index: usize) -> Result<usize, StateError> {
        let start =
            page_index
                .checked_mul(self.page_size)
                .ok_or(StateError::PageIndexOutOfRange {
                    page_index,
                    pages: self.pages(),
                })?;
        if start + self.page_size > self.context {
            return Err(StateError::PageBeyondContext {
                page_index,
                page_size: self.page_size,
                context: self.context,
            });
        }
        Ok(start)
    }

    /// The canonical encoding of this layout.
    ///
    /// A prefix cache is keyed by the layout as well as the weights, because a
    /// page's byte count and a snapshot's shape both follow from it. Two models
    /// with the same weights and a different layer split or head geometry store
    /// incompatible bytes, so this string has to change whenever any of the
    /// numbers below does.
    pub fn identity(&self) -> String {
        format!(
            "genie.qwen3_5-layout/3 kv={} page={} page_bytes={} context={} kv_row={} conv={} recurrent={} recurrent_fmt={} delta={} layers={}",
            self.kv_format.cache_namespace_tag(),
            self.page_size,
            self.page_bytes,
            self.context,
            self.kv_row_bytes,
            self.conv_bytes,
            self.recurrent_bytes,
            self.cached_state_format.layout_token(),
            self.delta_layers.len(),
            self.kinds
        )
    }
}

/// The two blobs a complete gated-delta snapshot carries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GatedDelta {
    /// Every gated-delta layer's convolution state, in layer order.
    pub convolution: Vec<u8>,
    /// Every gated-delta layer's recurrent state, in layer order.
    pub recurrent: Vec<u8>,
}

/// Zero-copy capture of one physical KV page handle from the model's live paged state.
pub fn capture_physical_page(
    model: &Model,
    layout: &StateLayout,
    page_index: usize,
) -> Result<Arc<PhysicalPage>, StateError> {
    let _ = layout.page_start(page_index)?;
    let page = model
        .kv_page(page_index)
        .ok_or(StateError::PageIndexOutOfRange {
            page_index,
            pages: layout.pages(),
        })?;
    if page.len() != layout.page_bytes() {
        return Err(StateError::PageLength {
            page_index,
            wanted: layout.page_bytes(),
            found: page.len(),
        });
    }
    Ok(Arc::clone(page))
}

/// Zero-copy attach of physical KV page handles directly into the model's live page table.
pub fn attach_physical_pages(
    model: &mut Model,
    layout: &StateLayout,
    pages: &[Arc<PhysicalPage>],
) -> Result<(), StateError> {
    for (page_index, page) in pages.iter().enumerate() {
        let _ = layout.page_start(page_index)?;
        if page.len() != layout.page_bytes() {
            return Err(StateError::PageLength {
                page_index,
                wanted: layout.page_bytes(),
                found: page.len(),
            });
        }
    }
    model.attach_kv_pages(pages).map_err(StateError::Device)
}

/// Read one page's raw bytes from the model's live paged KV state.
pub fn capture_page(
    model: &Model,
    layout: &StateLayout,
    page_index: usize,
) -> Result<Vec<u8>, StateError> {
    let page = capture_physical_page(model, layout, page_index)?;
    Ok(page.as_bytes().to_vec())
}

/// Allocate a physical page in the model's KV pool, copy `payload` into it
/// (e.g., after Cold Tier SSD read), and install it at `page_index`.
pub fn restore_page(
    model: &mut Model,
    layout: &StateLayout,
    page_index: usize,
    payload: &[u8],
) -> Result<Arc<PhysicalPage>, StateError> {
    let _ = layout.page_start(page_index)?;
    if payload.len() != layout.page_bytes() {
        return Err(StateError::PageLength {
            page_index,
            wanted: layout.page_bytes(),
            found: payload.len(),
        });
    }
    let page = Arc::new(model.kv_pool().allocate().map_err(StateError::Device)?);
    page.write_bytes(payload).map_err(StateError::Device)?;
    model
        .set_kv_page(page_index, Arc::clone(&page))
        .map_err(StateError::Device)?;
    Ok(page)
}

/// Round an IEEE-754 `f32` to `bf16` (round-to-nearest-even), matching
/// `kv_f32_to_bf16` in `nn_attn_paged.metal`.
pub fn f32_to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    if (bits & 0x7F80_0000) == 0x7F80_0000 {
        return ((bits >> 16) | u32::from((bits & 0x007F_FFFF) != 0)) as u16;
    }
    let rounding = 0x7FFF + ((bits >> 16) & 1);
    ((bits + rounding) >> 16) as u16
}

/// Widen a `bf16` bit pattern back to `f32` by zero-shifting into the upper 16 bits.
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Read every gated-delta layer's convolution and recurrent state.
///
/// The snapshot describes whatever is in the buffers now, so it is equally the
/// state before a block's forward and the state a prefix cache restores into.
/// Both tensors of every gated-delta layer are read, which is what makes it a
/// complete snapshot rather than half of one. Live GPU recurrent buffers stay
/// `fp32`; dormant snapshots encode `recurrent` on GPU into `bf16` (`Exact`)
/// or block-32 `int8` + `bf16` scale (`Int8`).
pub fn capture_gated_delta(model: &Model, layout: &StateLayout) -> Result<GatedDelta, StateError> {
    if layout.delta_layers.is_empty() {
        return Err(StateError::NoGatedDeltaLayer);
    }
    model.flush_pending_gdn()?;
    let mut convolution = Vec::with_capacity(layout.convolution_bytes());
    let expected_gpu_recurrent_bytes =
        layout.recurrent_elements_per_layer * std::mem::size_of::<f32>();

    let encoded_rec = model.device().buffer(layout.recurrent_bytes())?;
    let encoder = model.device().encode()?;
    for (idx, layer) in layout.delta_layers.iter().enumerate() {
        let (conv, state) = model
            .gated_delta_cache(*layer)
            .ok_or(StateError::NoGatedDeltaLayer)?;
        convolution.extend(conv.read_bytes());
        if state.len() != expected_gpu_recurrent_bytes {
            let _ = encoder.finish();
            return Err(StateError::SnapshotShape {
                part: "recurrent",
                layer: idx,
                wanted: expected_gpu_recurrent_bytes,
                found: state.len(),
            });
        }
        encode_recurrent_layer(
            &encoder,
            layout.cached_state_format,
            layout.recurrent_elements_per_layer,
            state,
            &encoded_rec,
            idx * layout.recurrent_bytes,
        )?;
    }
    encoder.finish()?;
    let recurrent = encoded_rec.read_bytes();

    debug_assert_eq!(convolution.len(), layout.convolution_bytes());
    debug_assert_eq!(recurrent.len(), layout.recurrent_bytes());
    Ok(GatedDelta {
        convolution,
        recurrent,
    })
}

/// Write every gated-delta layer's convolution and recurrent state from
/// borrowed slices without cloning the snapshot payload.
///
/// Both slices are checked against the shapes this model allocated before the
/// first byte is written, so a snapshot from another model is refused whole.
/// Dormant `bf16` or `int8` recurrent snapshots are decoded back to `fp32` on
/// GPU in one command buffer.
pub fn restore_gated_delta_from_slices(
    model: &mut Model,
    layout: &StateLayout,
    convolution: &[u8],
    recurrent: &[u8],
) -> Result<(), StateError> {
    if layout.delta_layers.is_empty() {
        return Err(StateError::NoGatedDeltaLayer);
    }
    if convolution.len() != layout.convolution_bytes() {
        return Err(StateError::SnapshotShape {
            part: "convolution",
            layer: layout.delta_layers.len().saturating_sub(1),
            wanted: layout.convolution_bytes(),
            found: convolution.len(),
        });
    }
    if recurrent.len() != layout.recurrent_bytes() {
        return Err(StateError::SnapshotShape {
            part: "recurrent",
            layer: layout.delta_layers.len().saturating_sub(1),
            wanted: layout.recurrent_bytes(),
            found: recurrent.len(),
        });
    }

    let mut convolution_offset = 0usize;
    model.discard_speculative_gdn();
    for layer in &layout.delta_layers {
        let (conv, _) = model
            .gated_delta_cache_mut(*layer)
            .ok_or(StateError::NoGatedDeltaLayer)?;
        let conv_end = convolution_offset + layout.conv_bytes;
        conv.write_bytes(&convolution[convolution_offset..conv_end])?;
        convolution_offset = conv_end;
    }

    model.decode_delta_recurrent_from_staging(
        &layout.delta_layers,
        layout.cached_state_format,
        layout.recurrent_elements_per_layer,
        layout.recurrent_bytes,
        recurrent,
    )?;

    Ok(())
}

/// Write every gated-delta layer's convolution and recurrent state.
///
/// Both blobs are checked against the shapes this model allocated before the
/// first byte is written, so a snapshot from another model is refused whole.
/// Dormant `bf16` or `int8` recurrent snapshots are decoded back to `fp32` when
/// writing into the live GPU buffers.
pub fn restore_gated_delta(
    model: &mut Model,
    layout: &StateLayout,
    snapshot: &GatedDelta,
) -> Result<(), StateError> {
    restore_gated_delta_from_slices(model, layout, &snapshot.convolution, &snapshot.recurrent)
}

#[cfg(test)]
mod layout_tests {
    use super::{StateError, StateLayout};
    use crate::config::TextConfig;

    /// The fixture's own configuration, written out here rather than read from
    /// disk so the arithmetic below can be checked by hand against it.
    ///
    /// Four layers with `full_attention_interval` 4 means only layer 3 is full
    /// attention and layers 0, 1 and 2 are gated delta. Two key-value heads of
    /// head_dim 32 give a 256 byte row; the convolution state is `(4-1) *
    /// (2*16*2 + 4*16) * 4` bytes and the recurrent state is `4 * 16 * 16 * 4`.
    fn fixture() -> TextConfig {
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
    }

    /// The layer split the model itself derives, checked through this module's
    /// accessor so the two cannot disagree about which layer is which.
    #[test]
    fn splits_the_layers_the_way_the_model_does() {
        let layout = StateLayout::new(&fixture(), 512, 32).expect("a 32 token page is legal");
        assert_eq!(
            layout.attention_layers(),
            &[3],
            "only layer 3 is full attention"
        );
        assert_eq!(
            layout.delta_layers(),
            &[0, 1, 2],
            "the rest are gated delta"
        );
    }

    /// The byte arithmetic, checked by hand against the fixture shapes: a page
    /// is `page_size` token rows of keys and of values, for each full-attention
    /// layer.
    #[test]
    fn page_bytes_follow_the_kernel_row_width() {
        let layout = StateLayout::new(&fixture(), 512, 32).expect("a 32 token page is legal");
        // 32 token rows, each 256 bytes, for keys and for values, in one layer.
        assert_eq!(layout.page_bytes(), 32 * 256 * 2);
    }

    /// The snapshot covers both tensors of every gated-delta layer, which is the
    /// point: a snapshot missing either half cannot advance the recurrent state.
    #[test]
    fn snapshot_bytes_cover_both_tensors_of_every_gated_delta_layer() {
        let layout = StateLayout::new(&fixture(), 512, 32).expect("a 32 token page is legal");
        assert_eq!(
            layout.convolution_bytes(),
            3 * 1536,
            "3 layers of 1536 bytes"
        );
        assert_eq!(
            layout.recurrent_bytes(),
            3 * 2048,
            "3 layers of 2048 bf16 bytes"
        );
        assert_eq!(layout.snapshot_bytes(), 3 * (1536 + 2048));
    }

    /// A bigger page is proportionally bigger, and a bigger context does not
    /// make a page bigger. These are separate facts and both have to hold: the
    /// page is a window of the context, not a share of it.
    #[test]
    fn page_size_scales_the_page_and_context_only_scales_the_page_count() {
        let short = StateLayout::new(&fixture(), 512, 32).expect("a page is legal");
        let wide = StateLayout::new(&fixture(), 512, 64).expect("a page is legal");
        let deep = StateLayout::new(&fixture(), 4096, 32).expect("a page is legal");

        assert_eq!(wide.page_bytes(), short.page_bytes() * 2);
        assert_eq!(
            deep.page_bytes(),
            short.page_bytes(),
            "the page is a window, not a share"
        );
        assert_eq!(short.pages(), 16);
        assert_eq!(deep.pages(), 128);
    }

    /// A context that is not a whole number of pages counts only the pages that
    /// fit. The remainder is not storable, so it must not be counted.
    #[test]
    fn a_partial_trailing_page_is_not_counted() {
        let layout = StateLayout::new(&fixture(), 100, 32).expect("a page is legal");
        assert_eq!(layout.pages(), 3, "3 whole pages fit in 100 tokens");
    }

    /// A page index past the end of the context is refused before any offset is
    /// computed, so a caller cannot read the padding a context does not have.
    #[test]
    fn refuses_a_page_that_would_reach_past_the_context() {
        let layout = StateLayout::new(&fixture(), 64, 32).expect("a page is legal");
        let error = layout
            .page_start(2)
            .expect_err("64 tokens hold exactly two pages");
        assert!(
            matches!(error, StateError::PageBeyondContext { page_index: 2, .. }),
            "got {error:?}"
        );
        assert!(layout.page_start(1).is_ok(), "the last whole page is legal");
    }

    /// A page index large enough to overflow the multiplication is refused
    /// rather than wrapping into a small offset that passes the bounds test.
    #[test]
    fn refuses_a_page_index_that_overflows() {
        let layout = StateLayout::new(&fixture(), 4096, 32).expect("a page is legal");
        let error = layout
            .page_start(usize::MAX)
            .expect_err("the token offset must not wrap");
        assert!(
            matches!(
                error,
                StateError::PageIndexOutOfRange {
                    page_index: usize::MAX,
                    ..
                }
            ),
            "got {error:?}"
        );
    }

    /// A zero token page is refused at construction rather than dividing by
    /// zero later, where it would look like a different failure.
    #[test]
    fn refuses_a_zero_token_page() {
        let error = StateLayout::new(&fixture(), 512, 0).expect_err("a page must hold a token");
        assert!(matches!(error, StateError::ZeroPageSize), "got {error:?}");
    }

    /// The layout identity is the namespace's third component, so it has to
    /// change whenever any number that moves a byte changes, and stay put when
    /// none does.
    #[test]
    fn layout_identity_moves_with_every_number_a_page_depends_on() {
        let base = StateLayout::new(&fixture(), 512, 32)
            .expect("a page is legal")
            .identity();

        assert_eq!(
            StateLayout::new(&fixture(), 512, 32)
                .expect("a page is legal")
                .identity(),
            base,
            "the same layout must produce the same identity, or every page is discarded"
        );

        for (other, why) in [
            (
                StateLayout::new(&fixture(), 512, 64).expect("a page is legal"),
                "page size",
            ),
            (
                StateLayout::new(&fixture(), 1024, 32).expect("a page is legal"),
                "context",
            ),
        ] {
            assert_ne!(other.identity(), base, "the identity must move with {why}");
        }

        let mut wider = fixture();
        wider.head_dim = 64;
        assert_ne!(
            StateLayout::new(&wider, 512, 32)
                .expect("a page is legal")
                .identity(),
            base,
            "the identity must move with the key-value row width"
        );

        let mut deeper = fixture();
        deeper.linear_conv_kernel_dim = 6;
        assert_ne!(
            StateLayout::new(&deeper, 512, 32)
                .expect("a page is legal")
                .identity(),
            base,
            "the identity must move with the convolution window"
        );

        let mut more = fixture();
        more.num_hidden_layers = 5;
        assert_ne!(
            StateLayout::new(&more, 512, 32)
                .expect("a page is legal")
                .identity(),
            base,
            "the identity must move with the layer count"
        );
    }

    /// Every shape a snapshot depends on belongs in the identity, because a
    /// snapshot of a different shape cannot be decoded into this model.
    #[test]
    fn layout_identity_covers_both_snapshot_tensors() {
        let base = StateLayout::new(&fixture(), 512, 32)
            .expect("a page is legal")
            .identity();

        let mut wider_conv = fixture();
        wider_conv.linear_num_key_heads = 4;
        assert_ne!(
            StateLayout::new(&wider_conv, 512, 32)
                .expect("a page is legal")
                .identity(),
            base,
            "the convolution width is part of the identity"
        );

        let mut wider_state = fixture();
        wider_state.linear_num_value_heads = 8;
        assert_ne!(
            StateLayout::new(&wider_state, 512, 32)
                .expect("a page is legal")
                .identity(),
            base,
            "the recurrent state is part of the identity"
        );
    }

    /// The identity records the layer split itself, so a model that alternates
    /// layers differently cannot share an identity with one that does not.
    #[test]
    fn layout_identity_records_the_layer_split() {
        let alternating = StateLayout::new(&fixture(), 512, 32)
            .expect("a page is legal")
            .identity();
        assert!(
            alternating.contains("layers=ddda"),
            "the split should read three gated-delta layers then one attention layer, got {alternating}"
        );

        let mut every_fourth = fixture();
        every_fourth.full_attention_interval = 2;
        let split = StateLayout::new(&every_fourth, 512, 32)
            .expect("a page is legal")
            .identity();
        assert!(split.contains("layers=dada"), "got {split}");
        assert_ne!(
            split, alternating,
            "a different split is a different identity"
        );
    }

    #[test]
    fn bf16_rne_rounding_and_special_values() {
        use super::{bf16_to_f32, f32_to_bf16};

        // Zeroes preserve sign.
        assert_eq!(f32_to_bf16(0.0), 0x0000);
        assert_eq!(f32_to_bf16(-0.0), 0x8000);
        assert_eq!(bf16_to_f32(0x0000).to_bits(), 0x0000_0000);
        assert_eq!(bf16_to_f32(0x8000).to_bits(), 0x8000_0000);

        // Exact representable values round-trip bit-for-bit.
        for &val in &[1.0f32, -1.0, 2.5, -0.125, 65536.0, -65536.0] {
            let bits = f32_to_bf16(val);
            assert_eq!(bf16_to_f32(bits), val, "exact round-trip for {val}");
        }

        // Tie-to-even:
        // 0x3F80_8000 is halfway between 0x3F80 (even LSB=0) and 0x3F81 (odd) -> rounds to 0x3F80.
        assert_eq!(f32_to_bf16(f32::from_bits(0x3F80_8000)), 0x3F80);
        // 0x3F81_8000 is halfway between 0x3F81 (odd LSB=1) and 0x3F82 (even) -> rounds to 0x3F82.
        assert_eq!(f32_to_bf16(f32::from_bits(0x3F81_8000)), 0x3F82);
        // Just above halfway -> rounds up even when LSB is 0.
        assert_eq!(f32_to_bf16(f32::from_bits(0x3F80_8001)), 0x3F81);

        // Subnormal f32 rounds cleanly to 0 or smallest bf16 subnormal.
        assert_eq!(f32_to_bf16(f32::from_bits(0x0000_0001)), 0x0000);
        assert_eq!(f32_to_bf16(f32::from_bits(0x0001_0000)), 0x0001);

        // Infinities and NaNs.
        assert_eq!(f32_to_bf16(f32::INFINITY), 0x7F80);
        assert_eq!(f32_to_bf16(f32::NEG_INFINITY), 0xFF80);
        assert!(bf16_to_f32(f32_to_bf16(f32::INFINITY)).is_infinite());
        assert!(bf16_to_f32(f32_to_bf16(f32::NEG_INFINITY)).is_infinite());

        // Signaling NaN whose upper 16 bits have zero mantissa must stay NaN (not collapse to Inf).
        let edge_nan = f32::from_bits(0x7F80_0001);
        let bf16_nan = f32_to_bf16(edge_nan);
        assert_ne!(bf16_nan & 0x007F, 0, "NaN mantissa must remain non-zero");
        assert!(bf16_to_f32(bf16_nan).is_nan());
        assert!(bf16_to_f32(f32_to_bf16(f32::NAN)).is_nan());
    }

    #[test]
    fn layout_identity_marks_bf16_recurrent_format() {
        let id = StateLayout::new(&fixture(), 512, 32)
            .expect("a page is legal")
            .identity();
        assert!(id.starts_with("genie.qwen3_5-layout/3 "), "got {id}");
        assert!(id.contains("recurrent_fmt=bf16"), "got {id}");

        let int8_layout = StateLayout::new_with_formats(
            &fixture(),
            512,
            32,
            metal::kv_pool::KvFormat::Int8,
            crate::state_codec::CachedStateFormat::Int8,
        )
        .expect("int8 layout is legal when recurrent elements % 32 == 0");
        let int8_id = int8_layout.identity();
        assert!(int8_id.contains("recurrent_fmt=int8_b32"), "got {int8_id}");
        assert_ne!(int8_id, id);
        // fixture has 4 * 16 * 16 = 1024 elements -> 32 blocks * 2 + 1024 = 1088 bytes/layer
        assert_eq!(int8_layout.recurrent_layer_bytes(), 1088);
        assert_eq!(int8_layout.recurrent_bytes(), 3 * 1088);
    }
}

#[cfg(all(test, feature = "device-tests"))]
mod device_tests {
    use std::path::{Path, PathBuf};

    use super::{capture_gated_delta, restore_gated_delta, GatedDelta, StateError, StateLayout};
    use crate::model::Model;
    use crate::state_codec::CachedStateFormat;

    fn fixture_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/fixture-q4")
    }

    #[test]
    fn capture_and_restore_gated_delta_bf16_round_trip() {
        let mut model = Model::open(&fixture_dir(), 32).expect("fixture opens");
        let layout = StateLayout::new(model.config(), 32, 16).expect("layout");

        // Advance a few tokens so GDN convolution and recurrent states are non-zero.
        for tok in [7u32, 11, 13, 17] {
            model.step(tok).expect("step");
        }

        // Read live fp32 recurrent buffers directly for ground-truth comparison.
        let live_fp32: Vec<Vec<f32>> = layout
            .delta_layers()
            .iter()
            .map(|&layer| {
                model
                    .gated_delta_cache(layer)
                    .expect("delta layer")
                    .1
                    .read_f32()
                    .expect("read_f32")
            })
            .collect();
        let total_fp32_bytes: usize = live_fp32.iter().map(|v| v.len() * 4).sum();

        let snap = capture_gated_delta(&model, &layout).expect("capture");
        assert_eq!(
            snap.recurrent.len(),
            total_fp32_bytes / 2,
            "dormant bf16 recurrent snapshot must be half of live fp32 bytes"
        );
        assert_eq!(snap.recurrent.len(), layout.recurrent_bytes());

        // Reject wrong-size snapshots (e.g. legacy fp32 size or truncated).
        let wrong_size = GatedDelta {
            convolution: snap.convolution.clone(),
            recurrent: vec![0u8; total_fp32_bytes],
        };
        let err = restore_gated_delta(&mut model, &layout, &wrong_size)
            .expect_err("legacy fp32 size must be rejected");
        assert!(
            matches!(
                err,
                StateError::SnapshotShape {
                    part: "recurrent",
                    ..
                }
            ),
            "got {err:?}"
        );

        // Reset model (zeroing GDN state), then restore and verify accuracy.
        model.reset();
        restore_gated_delta(&mut model, &layout, &snap).expect("restore");

        for (layer_idx, &layer) in layout.delta_layers().iter().enumerate() {
            let restored = model
                .gated_delta_cache(layer)
                .expect("delta layer")
                .1
                .read_f32()
                .expect("read_f32");
            assert_eq!(restored.len(), live_fp32[layer_idx].len());
            for (elem_idx, (&got, &want)) in
                restored.iter().zip(live_fp32[layer_idx].iter()).enumerate()
            {
                let tol = (4e-3 * want.abs()).max(1e-6);
                assert!(
                    (got - want).abs() <= tol,
                    "layer {layer} elem {elem_idx}: got {got}, want {want}, tol {tol}"
                );
            }
        }
    }

    #[test]
    fn capture_and_restore_gated_delta_int8_round_trip() {
        let mut model = Model::open(&fixture_dir(), 32).expect("fixture opens");
        let layout = StateLayout::new_with_formats(
            model.config(),
            32,
            16,
            metal::kv_pool::KvFormat::Fp32,
            CachedStateFormat::Int8,
        )
        .expect("int8 layout");

        for tok in [7u32, 11, 13, 17] {
            model.step(tok).expect("step");
        }

        let live_fp32: Vec<Vec<f32>> = layout
            .delta_layers()
            .iter()
            .map(|&layer| {
                model
                    .gated_delta_cache(layer)
                    .expect("delta layer")
                    .1
                    .read_f32()
                    .expect("read_f32")
            })
            .collect();

        let snap = capture_gated_delta(&model, &layout).expect("int8 capture");
        assert_eq!(snap.recurrent.len(), layout.recurrent_bytes());

        // Negative control: wrong-size snapshot must be refused.
        let bad = GatedDelta {
            convolution: snap.convolution.clone(),
            recurrent: vec![0u8; snap.recurrent.len() - 4],
        };
        assert!(matches!(
            restore_gated_delta(&mut model, &layout, &bad),
            Err(StateError::SnapshotShape {
                part: "recurrent",
                ..
            })
        ));

        model.reset();
        restore_gated_delta(&mut model, &layout, &snap).expect("int8 restore");

        for (layer_idx, &layer) in layout.delta_layers().iter().enumerate() {
            let restored = model
                .gated_delta_cache(layer)
                .expect("delta layer")
                .1
                .read_f32()
                .expect("read_f32");
            assert_eq!(restored.len(), live_fp32[layer_idx].len());
            for (block_idx, (want_blk, got_blk)) in live_fp32[layer_idx]
                .as_chunks::<{ metal::nn::STATE_CODEC_BLOCK }>()
                .0
                .iter()
                .zip(
                    restored
                        .as_chunks::<{ metal::nn::STATE_CODEC_BLOCK }>()
                        .0
                        .iter(),
                )
                .enumerate()
            {
                let max_abs = want_blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let tol = (max_abs / 127.0) * 0.65 + 1e-6;
                for (elem_idx, (&want, &got)) in want_blk.iter().zip(got_blk.iter()).enumerate() {
                    assert!(
                        (got - want).abs() <= tol,
                        "layer {layer} block {block_idx} elem {elem_idx}: got {got}, want {want}, tol {tol}"
                    );
                }
            }
        }
    }

    #[test]
    fn forward_block_state_only_with_checkpoints_matches_sequential_captures() {
        let mut ref_model = Model::open(&fixture_dir(), 64).expect("ref opens");
        let mut ckpt_model = Model::open(&fixture_dir(), 64).expect("ckpt opens");
        let layout = StateLayout::new_with_formats(
            ref_model.config(),
            64,
            16,
            metal::kv_pool::KvFormat::Fp32,
            CachedStateFormat::Int8,
        )
        .expect("int8 layout");

        let tokens: Vec<u32> = (1..=48u32).map(|i| (i * 7) % 200 + 1).collect();
        let ckpt_depths = [16usize, 32, 48];

        let mut ref_snaps = Vec::new();
        let mut prev = 0usize;
        for &d in &ckpt_depths {
            ref_model
                .forward_block_state_only(&tokens[prev..d])
                .expect("ref forward");
            ref_snaps.push(capture_gated_delta(&ref_model, &layout).expect("ref snap"));
            prev = d;
        }

        ckpt_model
            .forward_block_state_only_with_checkpoints(
                &tokens,
                CachedStateFormat::Int8,
                &ckpt_depths,
            )
            .expect("ckpt forward");
        assert_eq!(ckpt_model.position(), 48);

        for (slot, want) in ref_snaps.iter().enumerate() {
            let got = ckpt_model
                .read_text_gdn_checkpoint(slot)
                .expect("checkpoint slot present");
            assert_eq!(got.convolution.len(), want.convolution.len());
            assert_eq!(got.recurrent.len(), want.recurrent.len());
            // Conv states must match within matmul reduction tolerance across block widths.
            let got_conv: Vec<f32> = got
                .convolution
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            let want_conv: Vec<f32> = want
                .convolution
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            for (i, (&g, &w)) in got_conv.iter().zip(want_conv.iter()).enumerate() {
                assert!(
                    (g - w).abs() <= 5e-3,
                    "slot {slot} conv elem {i}: got {g}, want {w}"
                );
            }
            // Recurrent quantized states must match within 1 LSB due to WY vs step FP32 order.
            let got_f32 = crate::state_codec::dequantize_i8_b32_layer(
                &got.recurrent[..layout.recurrent_layer_bytes()],
                layout.recurrent_elements_per_layer(),
            )
            .expect("decode got");
            let want_f32 = crate::state_codec::dequantize_i8_b32_layer(
                &want.recurrent[..layout.recurrent_layer_bytes()],
                layout.recurrent_elements_per_layer(),
            )
            .expect("decode want");
            for (i, (&g, &w)) in got_f32.iter().zip(want_f32.iter()).enumerate() {
                assert!(
                    (g - w).abs() <= 5e-2,
                    "slot {slot} elem {i}: got {g}, want {w}"
                );
            }
        }
    }
}
