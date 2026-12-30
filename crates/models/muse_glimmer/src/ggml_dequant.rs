#![forbid(unsafe_code)]

//! Thin wrapper around [`blocks::gguf_dequant`] for CPU parity references
//! (`MuseGlimmerCpuModel::open_gguf`) and `mmproj` vision loaders
//! (`VisionCpuWeights::from_mmproj`).

use blocks::gguf::GgmlType;

use crate::weights::MuseGlimmerWeightError;

/// Dequantize a 2D GGML matrix (`[rows, cols]` where `cols = ne0` is contiguous)
/// stored as `ggml_type` into dense row-major `Vec<f32>`.
pub(crate) fn dequantize_ggml_matrix_to_f32(
    ggml_type: GgmlType,
    bytes: &[u8],
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>, MuseGlimmerWeightError> {
    blocks::gguf_dequant::dequantize_ggml_matrix_to_f32(
        ggml_type,
        bytes,
        rows,
        cols,
        "muse-glimmer",
    )
    .map_err(MuseGlimmerWeightError::UnsupportedQuantization)
}
