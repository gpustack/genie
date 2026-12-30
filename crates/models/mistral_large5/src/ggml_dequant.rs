#![forbid(unsafe_code)]

//! Thin wrapper around [`blocks::gguf_dequant`] for CPU parity references
//! (`MistralLarge5CpuModel::load_gguf` and `PixtralVisionCpuWeights::load_from_mmproj`).

use blocks::gguf::GgmlType;
use metal::nn::moe::GgmlMoeFormat;

use crate::weights::MistralLarge5WeightsError;

/// Dequantize a GGML 2D matrix `[rows, cols]` (`dims = [cols, rows]`) into row-major `Vec<f32>`.
pub(crate) fn dequantize_ggml_matrix_to_f32(
    ty: GgmlType,
    raw: &[u8],
    rows: usize,
    cols: usize,
    label: &str,
) -> Result<Vec<f32>, MistralLarge5WeightsError> {
    if !blocks::gguf_dequant::supports_ggml_cpu_dequant(ty) {
        return Err(MistralLarge5WeightsError::UnsupportedDtype(format!(
            "{label}: unsupported GgmlType {ty:?} for CPU dequantization"
        )));
    }
    blocks::gguf_dequant::dequantize_ggml_matrix_to_f32(ty, raw, rows, cols, label)
        .map_err(MistralLarge5WeightsError::UnsupportedQuantization)
}

/// Convert a [`GgmlMoeFormat`] back to its wire [`GgmlType`].
pub(crate) const fn moe_format_to_ggml_type(fmt: GgmlMoeFormat) -> GgmlType {
    match fmt {
        GgmlMoeFormat::Iq1S => GgmlType::Iq1S,
        GgmlMoeFormat::Iq1M => GgmlType::Iq1M,
        GgmlMoeFormat::Iq2Xxs => GgmlType::Iq2Xxs,
        GgmlMoeFormat::Iq2Xs => GgmlType::Iq2Xs,
        GgmlMoeFormat::Iq2S => GgmlType::Iq2S,
        GgmlMoeFormat::Iq3Xxs => GgmlType::Iq3Xxs,
        GgmlMoeFormat::Iq3S => GgmlType::Iq3S,
        GgmlMoeFormat::Iq4Xs => GgmlType::Iq4Xs,
        GgmlMoeFormat::Iq4Nl => GgmlType::Iq4Nl,
        GgmlMoeFormat::Q2_0 => GgmlType::Q2_0,
        GgmlMoeFormat::Q1_0 => GgmlType::Q1_0,
        GgmlMoeFormat::Mxfp4 => GgmlType::Mxfp4,
    }
}

/// Dequantize one routed MoE expert matrix `[out_features, in_features]` from GGML bytes.
pub(crate) fn dequantize_ggml_moe_expert_to_f32(
    fmt: GgmlMoeFormat,
    raw: &[u8],
    out_features: usize,
    in_features: usize,
    label: &str,
) -> Result<Vec<f32>, MistralLarge5WeightsError> {
    dequantize_ggml_matrix_to_f32(
        moe_format_to_ggml_type(fmt),
        raw,
        out_features,
        in_features,
        label,
    )
}
