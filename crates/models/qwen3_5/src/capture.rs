//! The layers a block forward keeps, and where their hidden rows land.
//!
//! A drafter consumes the target's hidden state at the layers its own
//! configuration names, at the target's own hidden width. This module is the
//! description of that contract: which layers, in what order, how wide, and how
//! many rows a block may fill.
//!
//! Two halves, on purpose. [`CaptureGeometry`] is pure arithmetic over
//! `(layers, rows, width)` and is checkable with no device present, so the shape
//! contract is a CPU fact rather than a claim about a GPU run.
//! [`CapturePlan`] adds the buffers and is the thing a block forward binds. The
//! plan allocates once and is then filled by every block, so the hidden rows
//! never cross the bus: a drafter reads them as a device buffer.
//!
//! # Width comes from the target, not from the caller
//!
//! A row is one token's residual stream after that layer completes, so it is
//! `hidden_size` wide for every captured layer, whether the layer is gated delta
//! or full attention. A layer kind that produced a different width would make
//! the captured rows unusable as one block, so there is no per-layer width to
//! configure and none is exposed.

use metal::nn::{Buffer, Device, GpuError};

/// Why a capture request could not be served.
///
/// Every variant is a refusal that happens **before** any buffer is allocated
/// and before any forward runs, so a rejected capture leaves the model's state
/// exactly as it was.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CaptureError {
    /// The request named no layer, so it would capture nothing.
    NoLayer,
    /// The request reserved no rows, so it could hold no block.
    ZeroRows,
    /// A named layer is not one this model has.
    LayerOutOfRange { layer: usize, layers: usize },
    /// The plan was built for fewer rows than the block asked for.
    ///
    /// A plan is allocated once and reused, so a longer block cannot borrow a
    /// slot that is too small. The caller re-plans for the longer block.
    BlockTooLong { rows: usize, capacity: usize },
}

impl std::fmt::Display for CaptureError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoLayer => formatter.write_str("a capture must name at least one layer"),
            Self::ZeroRows => formatter.write_str("a capture must reserve at least one row"),
            Self::LayerOutOfRange { layer, layers } => write!(
                formatter,
                "layer {layer} is not one of the {layers} layers this model has"
            ),
            Self::BlockTooLong { rows, capacity } => write!(
                formatter,
                "a block of {rows} rows does not fit a capture plan of {capacity} rows"
            ),
        }
    }
}

impl std::error::Error for CaptureError {}

/// The shape of a capture, with no device buffers attached.
///
/// This is the whole contract in three numbers, and it is deliberately
/// separable from [`CapturePlan`] so a caller — or a test — can check what a
/// capture will cost without opening a model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CaptureGeometry {
    layers: Vec<usize>,
    rows: usize,
    width: usize,
}

impl CaptureGeometry {
    /// The shape for `layers` at the target's `width`, holding `rows` rows.
    ///
    /// `layers` is kept in the order it was given rather than sorted: the
    /// drafter's configuration names the layers in the order it wants them, and
    /// reordering them here would silently transpose the block it reads.
    ///
    /// # Errors
    ///
    /// Returns [`CaptureError::NoLayer`] for an empty request,
    /// [`CaptureError::ZeroRows`] when no row was reserved, and
    /// [`CaptureError::LayerOutOfRange`] naming the first layer that is not one
    /// this model has. All three are decided here, so no buffer exists yet.
    pub fn new(layers: &[usize], rows: usize, width: usize) -> Result<Self, CaptureError> {
        if layers.is_empty() {
            return Err(CaptureError::NoLayer);
        }
        if rows == 0 {
            return Err(CaptureError::ZeroRows);
        }
        Ok(Self {
            layers: layers.to_vec(),
            rows,
            width,
        })
    }

    /// Check `layers` against a model of `layers_available` layers.
    ///
    /// The split from [`CaptureGeometry::new`] exists because the layer count
    /// comes from the model that will run the capture, and this module reads no
    /// model. A caller that already holds the count checks here; a caller that
    /// does not build the geometry and checks after.
    pub fn checked(
        layers: &[usize],
        rows: usize,
        width: usize,
        layers_available: usize,
    ) -> Result<Self, CaptureError> {
        let geometry = Self::new(layers, rows, width)?;
        for layer in layers {
            if *layer >= layers_available {
                return Err(CaptureError::LayerOutOfRange {
                    layer: *layer,
                    layers: layers_available,
                });
            }
        }
        Ok(geometry)
    }

    /// The captured layers, in the order they were requested.
    pub fn layers(&self) -> &[usize] {
        &self.layers
    }

    /// How many token rows each captured layer's slot holds.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// The hidden width of one row.
    pub fn width(&self) -> usize {
        self.width
    }

    /// How many float32 values one captured layer holds.
    pub fn floats_per_layer(&self) -> usize {
        self.rows * self.width
    }

    /// How many bytes one captured layer holds.
    pub fn bytes_per_layer(&self) -> usize {
        self.floats_per_layer() * std::mem::size_of::<f32>()
    }

    /// How many bytes the whole capture holds, across every captured layer.
    pub fn bytes(&self) -> usize {
        self.layers.len() * self.bytes_per_layer()
    }

    /// Whether a block of `rows` rows fits this plan.
    ///
    /// The check lives here rather than in the forward so a caller can ask
    /// before it commits to a block length.
    pub fn fits(&self, rows: usize) -> Result<(), CaptureError> {
        if rows > self.rows {
            return Err(CaptureError::BlockTooLong {
                rows,
                capacity: self.rows,
            });
        }
        Ok(())
    }

    /// Where `layer` lands in the requested order, if it is captured at all.
    pub fn slot_of(&self, layer: usize) -> Option<usize> {
        self.layers.iter().position(|index| *index == layer)
    }
}

/// The buffers a capture fills.
///
/// One slot per requested layer, each `rows * hidden_size` floats, plus a zero
/// buffer the block forward copies through. A block forward writes a layer's
/// slot with the same `add` kernel the residual path uses, bound to the zeros,
/// so the copy is one dispatch on the same encoder as the forward itself and
/// the captured rows never reach the host.
pub struct CapturePlan {
    geometry: CaptureGeometry,
    slots: Vec<Buffer>,
    /// A zeroed `[rows, width]` buffer. `add(x, zeros, slot)` is a copy, and it
    /// keeps the capture on kernels this model already compiles.
    zeros: Buffer,
}

impl CapturePlan {
    /// Allocate the buffers for an already validated `geometry`.
    ///
    /// The geometry is validated by [`CaptureGeometry::checked`] before it
    /// reaches here, so this only fails when an allocation fails.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError`] when a buffer cannot be allocated. Nothing is
    /// filled yet: a plan is inert until a block forward writes it.
    pub fn allocate(device: &Device, geometry: CaptureGeometry) -> Result<Self, GpuError> {
        let bytes = geometry.bytes_per_layer();
        let mut slots = Vec::with_capacity(geometry.layers().len());
        for _ in geometry.layers() {
            slots.push(device.buffer(bytes)?);
        }
        let mut zeros = device.buffer(bytes)?;
        zeros.zero();

        Ok(Self {
            geometry,
            slots,
            zeros,
        })
    }

    /// The shape this plan was built for.
    pub fn geometry(&self) -> &CaptureGeometry {
        &self.geometry
    }

    /// The captured layers, in the order they were requested.
    pub fn layers(&self) -> &[usize] {
        self.geometry.layers()
    }

    /// How many rows this plan holds.
    pub fn rows(&self) -> usize {
        self.geometry.rows()
    }

    /// The hidden width of one captured row.
    pub fn width(&self) -> usize {
        self.geometry.width()
    }

    /// The slots, in the requested order, for binding a chain of them.
    ///
    /// A block forward writes the first `n` rows of every slot for a block of
    /// `n` tokens, so a block shorter than the plan leaves the rows past `n`
    /// holding whatever the previous block put there. Read only the rows the
    /// block actually ran.
    pub fn slots(&self) -> &[Buffer] {
        &self.slots
    }

    /// One layer's slot, addressed by layer index rather than request order.
    pub fn slot(&self, layer: usize) -> Option<&Buffer> {
        self.geometry.slot_of(layer).map(|slot| &self.slots[slot])
    }

    /// Whether a block of `rows` rows fits this plan.
    pub fn fits(&self, rows: usize) -> Result<(), CaptureError> {
        self.geometry.fits(rows)
    }

    /// The zero buffer a captured row is copied through.
    pub(crate) fn zeros(&self) -> &Buffer {
        &self.zeros
    }
}

#[cfg(test)]
mod geometry_tests {
    use super::{CaptureError, CaptureGeometry};
    use crate::config::TextConfig;

    /// The fixture's configuration, so the width under test is the target's own
    /// rather than a number written twice.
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

    /// A capture of no layer would quietly collect nothing and let the drafter
    /// read an unwritten buffer, so it is refused rather than accepted.
    #[test]
    fn a_capture_with_no_layer_is_refused() {
        assert_eq!(
            CaptureGeometry::checked(&[], 4, 128, 4).expect_err("an empty capture is refused"),
            CaptureError::NoLayer
        );
    }

    /// A plan with no rows can never hold a block, so it is refused by name
    /// rather than allocated as a zero-byte buffer.
    #[test]
    fn a_capture_with_no_row_is_refused() {
        assert_eq!(
            CaptureGeometry::checked(&[0], 0, 128, 4).expect_err("no row is refused"),
            CaptureError::ZeroRows
        );
    }

    /// A layer this model does not have is refused by name, before anything is
    /// allocated.
    #[test]
    fn a_layer_the_model_does_not_have_is_refused_by_name() {
        let error = CaptureGeometry::checked(&[0, 4], 4, 128, 4)
            .expect_err("layer 4 is past the model's four layers");
        assert_eq!(
            error,
            CaptureError::LayerOutOfRange {
                layer: 4,
                layers: 4
            }
        );
        assert!(
            error.to_string().contains("layer 4"),
            "the message names the layer: {error}"
        );
    }

    /// The boundary case: the last layer this model has is accepted and the one
    /// past it is not. A gate that only tested an obviously out-of-range value
    /// would not have proved this.
    #[test]
    fn the_last_layer_is_accepted_and_the_one_past_it_is_not() {
        assert_eq!(
            CaptureGeometry::checked(&[3], 2, 128, 4).expect("layer 3 exists"),
            CaptureGeometry::new(&[3], 2, 128).expect("the shape itself is legal")
        );
        assert_eq!(
            CaptureGeometry::checked(&[4], 2, 128, 4).expect_err("layer 4 does not exist"),
            CaptureError::LayerOutOfRange {
                layer: 4,
                layers: 4
            }
        );
    }

    /// The requested order is the order the drafter asked for. Sorting it here
    /// would transpose the block it reads.
    #[test]
    fn the_requested_order_is_kept() {
        let geometry =
            CaptureGeometry::checked(&[3, 0, 2], 4, 128, 4).expect("all three layers exist");
        assert_eq!(geometry.layers(), &[3, 0, 2]);
        assert_eq!(geometry.slot_of(3), Some(0));
        assert_eq!(geometry.slot_of(0), Some(1));
        assert_eq!(geometry.slot_of(2), Some(2));
        assert_eq!(
            geometry.slot_of(1),
            None,
            "a layer that was not requested has no slot"
        );
    }

    /// One captured layer is `rows * hidden_size` floats, at the target's own
    /// width, for a gated-delta layer and a full-attention layer alike.
    #[test]
    fn one_slot_is_rows_at_the_targets_hidden_width() {
        let text = fixture();
        let geometry =
            CaptureGeometry::checked(&[0, 3], 6, text.hidden_size, text.num_hidden_layers)
                .expect("legal request");
        assert_eq!(geometry.width(), text.hidden_size);
        assert_eq!(geometry.floats_per_layer(), 6 * 128);
        assert_eq!(geometry.bytes_per_layer(), 6 * 128 * 4);
        assert_eq!(
            geometry.bytes(),
            2 * 6 * 128 * 4,
            "both layers cost the same, because the width is the model's"
        );
    }

    /// A block longer than the plan was built for is refused rather than
    /// truncated, because a truncated block would leave the tail rows reading
    /// whatever the previous block left there.
    #[test]
    fn a_block_longer_than_the_plan_is_refused() {
        let geometry = CaptureGeometry::checked(&[0], 4, 128, 4).expect("legal request");
        assert_eq!(geometry.fits(4), Ok(()), "the plan's own length fits");
        assert_eq!(
            geometry.fits(3),
            Ok(()),
            "a shorter block fits with rows left over"
        );
        assert_eq!(
            geometry.fits(5).expect_err("a longer block does not fit"),
            CaptureError::BlockTooLong {
                rows: 5,
                capacity: 4
            }
        );
    }

    /// The capture never widens or narrows with the row count: one row and many
    /// rows cost the same per row, which is what makes the plan reusable.
    #[test]
    fn the_cost_is_linear_in_rows() {
        let one = CaptureGeometry::checked(&[0, 1, 2], 1, 128, 4).expect("legal request");
        let many = CaptureGeometry::checked(&[0, 1, 2], 9, 128, 4).expect("legal request");
        assert_eq!(many.bytes_per_layer(), one.bytes_per_layer() * 9);
        assert_eq!(many.bytes(), one.bytes() * 9);
    }
}
