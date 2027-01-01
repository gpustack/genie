#![forbid(unsafe_code)]

use thiserror::Error;

use crate::weights::{Dtype, TinyAsrWeights};

#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    shape: Vec<usize>,
    data: Vec<f32>,
}

#[derive(Debug, Error)]
pub enum TensorError {
    #[error("missing tensor '{0}'")]
    MissingTensor(String),
    #[error("unsupported tensor dtype '{0}'")]
    UnsupportedDtype(String),
    #[error("invalid tensor operation: {0}")]
    Invalid(String),
    #[error("Metal GPU error: {0}")]
    Gpu(#[from] metal::nn::GpuError),
}

impl Tensor {
    pub fn new(shape: Vec<usize>, data: Vec<f32>) -> Result<Self, TensorError> {
        let expected = shape
            .iter()
            .try_fold(1usize, |acc, &dim| acc.checked_mul(dim));
        if expected != Some(data.len()) {
            return Err(TensorError::Invalid(format!(
                "shape {:?} does not match {} values",
                shape,
                data.len()
            )));
        }
        Ok(Self { shape, data })
    }

    pub fn from_weights(weights: &TinyAsrWeights, name: &str) -> Result<Self, TensorError> {
        let meta = weights
            .tensor(name)
            .ok_or_else(|| TensorError::MissingTensor(name.to_owned()))?;
        let data = weights
            .tensor_data(name)
            .ok_or_else(|| TensorError::Invalid(format!("tensor '{name}' has not been loaded")))?;
        match data {
            crate::weights::TensorData::F16(values) => {
                let data = values.iter().map(|bits| f16_to_f32(*bits)).collect();
                Self::new(meta.shape.clone(), data)
            }
            crate::weights::TensorData::F32(values) => {
                Self::new(meta.shape.clone(), values.clone())
            }
            crate::weights::TensorData::U32(_) => Err(TensorError::UnsupportedDtype(
                "U32 requires dequantization".to_owned(),
            )),
        }
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn data(&self) -> &[f32] {
        &self.data
    }

    pub fn data_mut(&mut self) -> &mut [f32] {
        &mut self.data
    }

    pub fn truncate_cols(&self, columns: usize) -> Result<Self, TensorError> {
        if self.shape.len() != 2 || columns > self.shape[1] {
            return Err(TensorError::Invalid(format!(
                "cannot truncate shape {:?} to {columns} columns",
                self.shape
            )));
        }
        let rows = self.shape[0];
        let old_columns = self.shape[1];
        let mut data = Vec::with_capacity(rows * columns);
        for row in 0..rows {
            let start = row * old_columns;
            data.extend_from_slice(&self.data[start..start + columns]);
        }
        Self::new(vec![rows, columns], data)
    }
}

pub fn dequantize_u32(
    weights: &TinyAsrWeights,
    weight_name: &str,
    scales_name: &str,
    biases_name: Option<&str>,
    group_size: usize,
    bits: u32,
) -> Result<Tensor, TensorError> {
    if group_size == 0 || !matches!(bits, 4 | 8) {
        return Err(TensorError::Invalid(format!(
            "unsupported quantization group_size={group_size}, bits={bits}"
        )));
    }
    let weight_meta = weights
        .tensor(weight_name)
        .ok_or_else(|| TensorError::MissingTensor(weight_name.to_owned()))?;
    let weight = weights.tensor_data(weight_name).ok_or_else(|| {
        TensorError::Invalid(format!("tensor '{weight_name}' has not been loaded"))
    })?;
    let scales = Tensor::from_weights(weights, scales_name)?;
    let biases = biases_name
        .map(|name| Tensor::from_weights(weights, name))
        .transpose()?;
    if weight_meta.shape.len() != 2 || scales.shape.len() != 2 {
        return Err(TensorError::Invalid(
            "quantized weights and scales must be matrices".to_owned(),
        ));
    }
    let rows = weight_meta.shape[0];
    let packed_columns = weight_meta.shape[1];
    let groups = scales.shape[1];
    if scales.shape[0] != rows
        || biases
            .as_ref()
            .is_some_and(|tensor| tensor.shape != scales.shape)
        || groups == 0
        || packed_columns * (32 / bits as usize) != groups * group_size
    {
        return Err(TensorError::Invalid(
            "quantized weight, scale, and bias shapes are inconsistent".to_owned(),
        ));
    }
    let packed = match weight {
        crate::weights::TensorData::U32(values) => values,
        _ => {
            return Err(TensorError::UnsupportedDtype(
                "expected U32 quantized weights".to_owned(),
            ))
        }
    };
    let f16_arithmetic = weights
        .tensor(scales_name)
        .is_some_and(|meta| meta.dtype == Dtype::F16)
        && biases_name
            .map(|name| {
                weights
                    .tensor(name)
                    .is_some_and(|meta| meta.dtype == Dtype::F16)
            })
            .unwrap_or(true);
    let codes_per_word = 32 / bits as usize;
    let mask = (1u32 << bits) - 1;
    let mut output = vec![0.0; rows * packed_columns * codes_per_word];
    for row in 0..rows {
        for word in 0..packed_columns {
            let word_value = packed[row * packed_columns + word];
            for slot in 0..codes_per_word {
                let column = word * codes_per_word + slot;
                let group = column / group_size;
                let code = (word_value >> (slot * bits as usize)) & mask;
                let scale = scales.data[row * groups + group];
                let bias = biases
                    .as_ref()
                    .map(|tensor| tensor.data[row * groups + group])
                    .unwrap_or(0.0);
                let value = if f16_arithmetic {
                    f16_to_f32(f32_to_f16(code as f32 * scale + bias))
                } else {
                    code as f32 * scale + bias
                };
                output[row * packed_columns * codes_per_word + column] = value;
            }
        }
    }
    Tensor::new(vec![rows, packed_columns * codes_per_word], output)
}

pub fn linear(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
) -> Result<Tensor, TensorError> {
    if input.shape.len() != 2 || weight.shape.len() != 2 {
        return Err(TensorError::Invalid(
            "linear expects two-dimensional input and weight".to_owned(),
        ));
    }
    let batch = input.shape[0];
    let input_columns = input.shape[1];
    let output_rows = weight.shape[0];
    let weight_columns = weight.shape[1];
    if input_columns != weight_columns {
        return Err(TensorError::Invalid(format!(
            "input has {input_columns} columns but weight has {weight_columns}"
        )));
    }
    if bias.is_some_and(|tensor| tensor.data.len() != output_rows) {
        return Err(TensorError::Invalid(
            "linear bias length does not match output rows".to_owned(),
        ));
    }
    let mut output = vec![0.0; batch * output_rows];
    for row in 0..batch {
        for out in 0..output_rows {
            let mut value = bias.map(|tensor| tensor.data[out]).unwrap_or(0.0);
            for column in 0..input_columns {
                value += input.data[row * input_columns + column]
                    * weight.data[out * weight_columns + column];
            }
            output[row * output_rows + out] = value;
        }
    }
    Tensor::new(vec![batch, output_rows], output)
}

pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exponent = ((bits >> 10) & 0x1f) as u32;
    let mantissa = (bits & 0x03ff) as u32;
    let bits = if exponent == 0 {
        if mantissa == 0 {
            sign
        } else {
            let mut mantissa = mantissa;
            let mut exponent = 113u32;
            while mantissa & 0x0400 == 0 {
                mantissa <<= 1;
                exponent -= 1;
            }
            mantissa &= 0x03ff;
            sign | (exponent << 23) | (mantissa << 13)
        }
    } else if exponent == 0x1f {
        sign | 0x7f80_0000 | (mantissa << 13)
    } else {
        sign | ((exponent + 112) << 23) | (mantissa << 13)
    };
    f32::from_bits(bits)
}

pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x007f_ffff;
    if exponent == 0xff {
        return sign | 0x7c00 | (mantissa >> 13) as u16;
    }
    let half_exponent = exponent - 112;
    if half_exponent >= 31 {
        return sign | 0x7c00;
    }
    if half_exponent > 0 {
        let significand = 0x0080_0000 | mantissa;
        let mut rounded = significand >> 13;
        let remainder = significand & 0x1fff;
        if remainder > 0x1000 || (remainder == 0x1000 && rounded & 1 == 1) {
            rounded += 1;
        }
        if rounded == 0x0800 {
            rounded = 0x0400;
            return sign | (((half_exponent + 1) as u16) << 10) | ((rounded & 0x03ff) as u16);
        }
        return sign | ((half_exponent as u16) << 10) | ((rounded & 0x03ff) as u16);
    }

    let scaled = (value.abs() as f64) * 16_777_216.0;
    let floor = scaled.floor();
    let fraction = scaled - floor;
    let mut rounded = floor as u32;
    if fraction > 0.5 || (fraction == 0.5 && rounded & 1 == 1) {
        rounded += 1;
    }
    if rounded >= 0x0400 {
        return sign | 0x0400;
    }
    sign | rounded as u16
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::TinyAsrWeights;
    use std::fs;

    #[test]
    fn converts_f16_values() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x0001), 2.0_f32.powi(-24));
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f32_to_f16(-2.0), 0xc000);
        assert_eq!(f32_to_f16(2.0_f32.powi(-24)), 0x0001);
    }

    #[test]
    fn dequantizes_f16_with_single_rounding() {
        let dir = tempfile::tempdir().unwrap();
        let header = serde_json::json!({
            "weight": { "dtype": "U32", "shape": [1, 2], "data_offsets": [0, 8] },
            "scales": { "dtype": "F16", "shape": [1, 2], "data_offsets": [8, 12] },
            "biases": { "dtype": "F16", "shape": [1, 2], "data_offsets": [12, 16] }
        });
        let header = serde_json::to_vec(&header).unwrap();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(&header);
        bytes.extend_from_slice(&0x5aca_a521_u32.to_le_bytes());
        bytes.extend_from_slice(&0x5f41_b1dd_u32.to_le_bytes());
        bytes.extend_from_slice(&0x2093_u16.to_le_bytes());
        bytes.extend_from_slice(&0x3c00_u16.to_le_bytes());
        bytes.extend_from_slice(&0xbcb7_u16.to_le_bytes());
        bytes.extend_from_slice(&0x0000_u16.to_le_bytes());
        fs::write(dir.path().join("model.safetensors"), bytes).unwrap();
        let weights = TinyAsrWeights::open(dir.path()).unwrap();
        let tensor = dequantize_u32(&weights, "weight", "scales", Some("biases"), 4, 8).unwrap();
        let actual: Vec<u16> = tensor.data()[..4]
            .iter()
            .map(|value| f32_to_f16(*value))
            .collect();
        assert_eq!(actual, [0xbb12, 0x34ba, 0x3902, 0xb5ff]);
    }

    #[test]
    fn linear_computes_matrix_product() {
        let input = Tensor::new(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let weight = Tensor::new(vec![2, 2], vec![1.0, 0.0, 0.0, 1.0]).unwrap();
        let bias = Tensor::new(vec![2], vec![0.5, -0.5]).unwrap();
        let output = linear(&input, &weight, Some(&bias)).unwrap();
        assert_eq!(output.shape(), &[2, 2]);
        assert_eq!(output.data(), &[1.5, 1.5, 3.5, 3.5]);
    }

    #[test]
    fn dequantizes_affine_u32() {
        let dir = tempfile::tempdir().unwrap();
        let header = serde_json::json!({
            "weight": { "dtype": "U32", "shape": [1, 2], "data_offsets": [0, 8] },
            "scales": { "dtype": "F32", "shape": [1, 2], "data_offsets": [8, 16] },
            "biases": { "dtype": "F32", "shape": [1, 2], "data_offsets": [16, 24] }
        });
        let header = serde_json::to_vec(&header).unwrap();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(&header);
        bytes.extend_from_slice(&0x0403_0201_u32.to_le_bytes());
        bytes.extend_from_slice(&0x0807_0605_u32.to_le_bytes());
        for value in [1.0_f32, 2.0] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        for value in [0.5_f32, 1.0] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        fs::write(dir.path().join("model.safetensors"), bytes).unwrap();
        let weights = TinyAsrWeights::open(dir.path()).unwrap();
        let tensor = dequantize_u32(&weights, "weight", "scales", Some("biases"), 4, 8).unwrap();
        assert_eq!(tensor.shape(), &[1, 8]);
        assert_eq!(tensor.data()[..4], [1.5, 2.5, 3.5, 4.5]);
        assert_eq!(tensor.data()[4..], [11.0, 13.0, 15.0, 17.0]);
    }
}
