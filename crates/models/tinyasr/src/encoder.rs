#![forbid(unsafe_code)]

pub mod decoder;
pub mod layer;

use crate::audio::TinyAsrFeatures;
use crate::tensor::{dequantize_u32, linear, Tensor, TensorError};
use crate::weights::{Dtype, TinyAsrWeights};

#[derive(Debug, Clone, PartialEq)]
struct Image {
    height: usize,
    width: usize,
    channels: usize,
    data: Vec<f32>,
}

impl Image {
    fn new(
        height: usize,
        width: usize,
        channels: usize,
        data: Vec<f32>,
    ) -> Result<Self, TensorError> {
        if height * width * channels != data.len() {
            return Err(TensorError::Invalid(
                "image shape does not match data".to_owned(),
            ));
        }
        Ok(Self {
            height,
            width,
            channels,
            data,
        })
    }
}

pub fn encoder_embed(
    weights: &TinyAsrWeights,
    features: &TinyAsrFeatures,
    language: usize,
) -> Result<Tensor, TensorError> {
    let mut image = Image::new(
        features.num_frames(),
        crate::audio::TINYASR_BINS,
        1,
        features.data().to_vec(),
    )?;
    for (index, (stride_h, stride_w)) in [(1, 1), (2, 2), (1, 2)].into_iter().enumerate() {
        let prefix = format!("encoder_embed.conv.{}", [0, 4, 7][index]);
        let weight = load_tensor(weights, &format!("{prefix}.weight"))?;
        let bias = load_optional_tensor(weights, &format!("{prefix}.bias"))?;
        let padding = if index == 0 { (0, 1) } else { (0, 0) };
        image = conv2d(
            &image,
            &weight,
            bias.as_ref(),
            (stride_h, stride_w),
            padding,
            false,
        )?;
        for value in &mut image.data {
            *value = swoosh(*value, false);
        }
    }

    let prefix = "encoder_embed.convnext";
    let mut residual_base = image.clone();
    let depthwise = load_tensor(weights, &format!("{prefix}.depthwise_conv.weight"))?;
    let depthwise_bias = load_optional_tensor(weights, &format!("{prefix}.depthwise_conv.bias"))?;
    image = conv2d(
        &image,
        &depthwise,
        depthwise_bias.as_ref(),
        (1, 1),
        (3, 3),
        true,
    )?;
    let pointwise1 = load_tensor(weights, &format!("{prefix}.pointwise_conv1.weight"))?;
    let pointwise1_bias = load_optional_tensor(weights, &format!("{prefix}.pointwise_conv1.bias"))?;
    let mut projected = linear_image(&image, &pointwise1, pointwise1_bias.as_ref())?;
    for value in &mut projected.data {
        *value = swoosh(*value, true);
    }
    let pointwise2 = load_tensor(weights, &format!("{prefix}.pointwise_conv2.weight"))?;
    let pointwise2_bias = load_optional_tensor(weights, &format!("{prefix}.pointwise_conv2.bias"))?;
    let residual = linear_image(&projected, &pointwise2, pointwise2_bias.as_ref())?;
    for (value, residual) in residual_base.data.iter_mut().zip(residual.data) {
        *value += residual;
    }
    image = residual_base;

    let flattened = flatten_output(&image);
    let output_weight = load_tensor(weights, "encoder_embed.out.weight")?;
    let output_bias = load_optional_tensor(weights, "encoder_embed.out.bias")?;
    let mut output = linear_tensor(&flattened, &output_weight, output_bias.as_ref())?;
    let norm_bias = load_tensor(weights, "encoder_embed.out_norm.bias")?;
    let log_scale = load_tensor(weights, "encoder_embed.out_norm.log_scale")?;
    apply_bias_norm(&mut output, &norm_bias, log_scale.data()[0])?;
    let language_embedding = load_tensor(weights, "lang_embed.weight")?;
    if language >= language_embedding.shape()[0] {
        return Err(TensorError::Invalid(
            "language index is out of range".to_owned(),
        ));
    }
    let language_row = language * language_embedding.shape()[1];
    let rows = output.shape()[0];
    let columns = output.shape()[1];
    let output_data = output.data_mut();
    for row in 0..rows {
        for column in 0..columns {
            output_data[row * columns + column] += language_embedding.data()[language_row + column];
        }
    }
    Ok(output)
}

pub(crate) fn load_tensor(weights: &TinyAsrWeights, name: &str) -> Result<Tensor, TensorError> {
    let meta = weights
        .tensor(name)
        .ok_or_else(|| TensorError::MissingTensor(name.to_owned()))?;
    if meta.dtype == Dtype::U32 {
        let base = name.strip_suffix(".weight").ok_or_else(|| {
            TensorError::Invalid(format!("quantized tensor '{name}' has no .weight suffix"))
        })?;
        let scales = format!("{base}.scales");
        let biases = format!("{base}.biases");
        let biases = weights.tensor(&biases).map(|_| biases);
        dequantize_u32(weights, name, &scales, biases.as_deref(), 64, 8)
    } else {
        Tensor::from_weights(weights, name)
    }
}

fn load_optional_tensor(
    weights: &TinyAsrWeights,
    name: &str,
) -> Result<Option<Tensor>, TensorError> {
    if weights.tensor(name).is_some() {
        load_tensor(weights, name).map(Some)
    } else {
        Ok(None)
    }
}

fn conv2d(
    input: &Image,
    weight: &Tensor,
    bias: Option<&Tensor>,
    stride: (usize, usize),
    padding: (usize, usize),
    depthwise: bool,
) -> Result<Image, TensorError> {
    if weight.shape().len() != 4 || stride.0 == 0 || stride.1 == 0 {
        return Err(TensorError::Invalid(
            "invalid convolution shape or stride".to_owned(),
        ));
    }
    let output_channels = weight.shape()[0];
    let kernel_height = weight.shape()[2];
    let kernel_width = weight.shape()[3];
    if depthwise {
        if weight.shape()[1] != 1 || input.channels != output_channels {
            return Err(TensorError::Invalid(
                "depthwise convolution shape mismatch".to_owned(),
            ));
        }
    } else if weight.shape()[1] != input.channels {
        return Err(TensorError::Invalid(
            "convolution input channel mismatch".to_owned(),
        ));
    }
    if bias.is_some_and(|tensor| tensor.data().len() != output_channels) {
        return Err(TensorError::Invalid(
            "convolution bias length mismatch".to_owned(),
        ));
    }
    let output_height = (input.height + 2 * padding.0 - kernel_height) / stride.0 + 1;
    let output_width = (input.width + 2 * padding.1 - kernel_width) / stride.1 + 1;
    let input_channels = if depthwise { 1 } else { input.channels };
    let mut output = vec![0.0; output_height * output_width * output_channels];
    for out_y in 0..output_height {
        for out_x in 0..output_width {
            for out_channel in 0..output_channels {
                let mut value = bias.map(|tensor| tensor.data()[out_channel]).unwrap_or(0.0);
                for kernel_y in 0..kernel_height {
                    for kernel_x in 0..kernel_width {
                        let input_y = out_y * stride.0 + kernel_y;
                        let input_x = out_x * stride.1 + kernel_x;
                        if input_y < padding.0 || input_x < padding.1 {
                            continue;
                        }
                        let input_y = input_y - padding.0;
                        let input_x = input_x - padding.1;
                        if input_y >= input.height || input_x >= input.width {
                            continue;
                        }
                        for input_channel in 0..input_channels {
                            let input_channel = if depthwise {
                                out_channel
                            } else {
                                input_channel
                            };
                            let input_index =
                                (input_y * input.width + input_x) * input.channels + input_channel;
                            let weight_channel = if depthwise { 0 } else { input_channel };
                            let weight_index = ((out_channel * input_channels + weight_channel)
                                * kernel_height
                                + kernel_y)
                                * kernel_width
                                + kernel_x;
                            value += input.data[input_index] * weight.data()[weight_index];
                        }
                    }
                }
                output[(out_y * output_width + out_x) * output_channels + out_channel] = value;
            }
        }
    }
    Image::new(output_height, output_width, output_channels, output)
}

fn linear_image(
    input: &Image,
    weight: &Tensor,
    bias: Option<&Tensor>,
) -> Result<Image, TensorError> {
    let rows = input.height * input.width;
    let input_tensor = Tensor::new(vec![rows, input.channels], input.data.clone())?;
    let output = linear_tensor(&input_tensor, weight, bias)?;
    Image::new(
        input.height,
        input.width,
        output.shape()[1],
        output.data().to_vec(),
    )
}

fn linear_tensor(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
) -> Result<Tensor, TensorError> {
    let weight = if weight.shape().len() == 4 && weight.shape()[2] == 1 && weight.shape()[3] == 1 {
        Tensor::new(
            vec![weight.shape()[0], weight.shape()[1]],
            weight.data().to_vec(),
        )?
    } else {
        weight.clone()
    };
    let input_columns = input.shape()[1];
    let weight = if weight.shape()[1] > input_columns {
        weight.truncate_cols(input_columns)?
    } else {
        weight.clone()
    };
    linear(input, &weight, bias)
}

fn flatten_output(image: &Image) -> Tensor {
    let mut data = Vec::with_capacity(image.height * image.width * image.channels);
    for time in 0..image.height {
        for channel in 0..image.channels {
            for width in 0..image.width {
                data.push(image.data[(time * image.width + width) * image.channels + channel]);
            }
        }
    }
    Tensor::new(vec![image.height, image.width * image.channels], data)
        .expect("flattened image shape is valid")
}

fn apply_bias_norm(tensor: &mut Tensor, bias: &Tensor, log_scale: f32) -> Result<(), TensorError> {
    if tensor.shape().len() != 2 || bias.data().len() != tensor.shape()[1] {
        return Err(TensorError::Invalid("bias norm shape mismatch".to_owned()));
    }
    let rows = tensor.shape()[0];
    let columns = tensor.shape()[1];
    let scale = log_scale.exp();
    let mut output = tensor.data().to_vec();
    for row in 0..rows {
        let mut variance = 0.0;
        for column in 0..columns {
            let difference = output[row * columns + column] - bias.data()[column];
            variance += difference * difference;
        }
        variance /= columns as f32;
        let multiplier = scale / variance.sqrt();
        for column in 0..columns {
            output[row * columns + column] *= multiplier;
        }
    }
    *tensor = Tensor::new(tensor.shape().to_vec(), output)?;
    Ok(())
}

fn swoosh(value: f32, left: bool) -> f32 {
    let (shift, constant) = if left {
        (4.0, 0.035)
    } else {
        (1.0, 0.313_261_7)
    };
    softplus(value - shift) - 0.08 * value - constant
}

fn softplus(value: f32) -> f32 {
    value.max(0.0) + (1.0 + (-value.abs()).exp()).ln()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pointwise_convolution_matches_linear() {
        let input = Image::new(1, 2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let weight = Tensor::new(vec![1, 2, 1, 1], vec![2.0, 1.0]).unwrap();
        let output = conv2d(&input, &weight, None, (1, 1), (0, 0), false).unwrap();
        assert_eq!(output.data, vec![4.0, 10.0]);
    }

    #[test]
    fn flatten_uses_channel_major_columns() {
        let image = Image::new(1, 2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let flattened = flatten_output(&image);
        assert_eq!(flattened.data(), &[1.0, 3.0, 2.0, 4.0]);
    }
}
