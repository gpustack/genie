#![forbid(unsafe_code)]

use super::{apply_bias_norm, linear_tensor, load_optional_tensor, load_tensor, swoosh};
use crate::tensor::{Tensor, TensorError};
use crate::weights::TinyAsrWeights;

pub fn zip_layer(
    input: &Tensor,
    weights: &TinyAsrWeights,
    prefix: &str,
    positions: &Tensor,
    num_heads: usize,
    query_dim: usize,
    pos_head_dim: usize,
) -> Result<Tensor, TensorError> {
    let original = input.clone();
    let attention = attention(
        input,
        positions,
        weights,
        &format!("{prefix}self_attn_weights"),
        num_heads,
        query_dim,
        pos_head_dim,
    )?;
    let mut x = feed_forward(input, weights, &format!("{prefix}feed_forward1"))?;
    let joined = linear_named(&x, weights, &format!("{prefix}nonlin_attention.in_proj"))?;
    let hidden = joined.shape()[1] / 3;
    let gate = select_columns(&joined, 0, hidden)?;
    let value = select_columns(&joined, hidden, hidden)?;
    let z = select_columns(&joined, 2 * hidden, hidden)?;
    let gated = map2(&gate, &value, |gate, value| gate.tanh() * value)?;
    let attended = matmul(&attention[0], &gated, false)?;
    let weighted = map2(&attended, &z, |left, right| left * right)?;
    let projected = linear_named(
        &weighted,
        weights,
        &format!("{prefix}nonlin_attention.out_proj"),
    )?;
    x = add(&x, &projected)?;

    for index in 1..=2 {
        let self_attention = format!("{prefix}self_attn{index}");
        let value = linear_named(&x, weights, &format!("{self_attention}.in_proj"))?;
        let value_dim = value.shape()[1] / num_heads;
        let attended = attend(&attention, &value, num_heads, value_dim)?;
        let projected = linear_named(&attended, weights, &format!("{self_attention}.out_proj"))?;
        x = add(&x, &projected)?;
        x = convolution_module(&x, weights, &format!("{prefix}conv_module{index}"))?;
        x = feed_forward(&x, weights, &format!("{prefix}feed_forward{}", index + 1))?;
        if index == 1 {
            let scale = load_tensor(weights, &format!("{prefix}bypass_mid.bypass_scale"))?;
            x = residual_scale(&original, &x, &scale)?;
        }
    }

    let normalized = apply_norm(&x, weights, &format!("{prefix}norm"))?;
    let scale = load_tensor(weights, &format!("{prefix}bypass.bypass_scale"))?;
    residual_scale(&original, &normalized, &scale)
}

pub fn encode(
    weights: &TinyAsrWeights,
    config: &crate::config::TinyAsrConfig,
    features: &crate::audio::TinyAsrFeatures,
    language: usize,
) -> Result<Tensor, TensorError> {
    let mut x = super::encoder_embed(weights, features, language)?;
    let stacks = runtime_usize(config, "n_stacks")?;
    let mut outputs = Vec::with_capacity(stacks);
    for stack in 0..stacks {
        let dim = runtime_usize(config, &format!("encoder_dim.{stack}"))?;
        let layers = runtime_usize(config, &format!("num_encoder_layers.{stack}"))?;
        let downsample_factor = runtime_usize(config, &format!("downsampling_factor.{stack}"))?;
        let num_heads = runtime_usize(config, &format!("num_heads.{stack}"))?;
        let query_dim = runtime_usize(config, &format!("query_head_dim.{stack}"))?;
        let pos_head_dim = runtime_usize(config, &format!("pos_head_dim.{stack}"))?;
        let pos_dim = runtime_usize(config, "pos_dim")?;
        let stack_input = if downsample_factor > 1 {
            pad_or_truncate_channels(&x, dim)?
        } else {
            x.clone()
        };
        let mut y = if downsample_factor > 1 {
            let bias = load_tensor(
                weights,
                &format!("encoder.encoders.{stack}.downsample.bias"),
            )?;
            downsample(&stack_input, &bias)?
        } else {
            stack_input.clone()
        };
        let positions = positions(y.shape()[0], pos_dim)?;
        for layer in 0..layers {
            let prefix = if downsample_factor > 1 {
                format!("encoder.encoders.{stack}.encoder.layers.{layer}.")
            } else {
                format!("encoder.encoders.{stack}.layers.{layer}.")
            };
            y = zip_layer(
                &y,
                weights,
                &prefix,
                &positions,
                num_heads,
                query_dim,
                pos_head_dim,
            )?;
        }
        x = if downsample_factor > 1 {
            let upsampled = repeat_frames(&y, downsample_factor)?;
            let upsampled = truncate_rows(&upsampled, stack_input.shape()[0])?;
            let scale = load_tensor(
                weights,
                &format!("encoder.encoders.{stack}.out_combiner.bypass_scale"),
            )?;
            residual_scale(&stack_input, &upsampled, &scale)?
        } else {
            y
        };
        outputs.push(x.clone());
    }
    for earlier in outputs[..outputs.len().saturating_sub(1)].iter().rev() {
        if earlier.shape()[1] > x.shape()[1] {
            let extra = select_columns(earlier, x.shape()[1], earlier.shape()[1] - x.shape()[1])?;
            x = concat_columns(&x, &extra)?;
        }
    }
    let bias = load_tensor(weights, "encoder.downsample_output.bias")?;
    downsample(&x, &bias)
}

pub fn positions(frames: usize, dimensions: usize) -> Result<Tensor, TensorError> {
    if frames == 0 || dimensions < 2 || !dimensions.is_multiple_of(2) {
        return Err(TensorError::Invalid(
            "invalid position dimensions".to_owned(),
        ));
    }
    let rows = 2 * frames - 1;
    let mut data = vec![0.0; rows * dimensions];
    for row in 0..rows {
        let lag = row as i64 - (frames as i64 - 1);
        let lag_float = lag as f64;
        let root = (dimensions as f64).sqrt();
        let value = root * lag_float.signum() * (1.0 + lag_float.abs() / root).ln();
        for index in 0..dimensions / 2 {
            let angle = (value * (2.0 * core::f64::consts::PI / dimensions as f64)).atan()
                * (index + 1) as f64;
            data[row * dimensions + index * 2] = angle.cos() as f32;
            data[row * dimensions + index * 2 + 1] = angle.sin() as f32;
        }
        data[row * dimensions + dimensions - 1] = 1.0;
    }
    Tensor::new(vec![rows, dimensions], data)
}

pub(crate) fn runtime_usize(
    config: &crate::config::TinyAsrConfig,
    key: &str,
) -> Result<usize, TensorError> {
    let value = config
        .runtime_config
        .get(key)
        .ok_or_else(|| TensorError::Invalid(format!("missing runtime_config entry '{key}'")))?;
    usize::try_from(*value)
        .map_err(|_| TensorError::Invalid(format!("runtime_config entry '{key}' is negative")))
}

fn downsample(input: &Tensor, bias: &Tensor) -> Result<Tensor, TensorError> {
    if input.shape().len() != 2 || bias.data().is_empty() {
        return Err(TensorError::Invalid("invalid downsample shapes".to_owned()));
    }
    let factor = bias.data().len();
    let rows = input.shape()[0];
    let columns = input.shape()[1];
    let weights = softmax(&Tensor::new(vec![1, factor], bias.data().to_vec())?)?;
    let output_rows = rows.div_ceil(factor);
    let mut output = vec![0.0; output_rows * columns];
    for row in 0..output_rows {
        for column in 0..columns {
            let mut value = 0.0;
            for index in 0..factor {
                let source = (row * factor + index).min(rows - 1);
                value += input.data()[source * columns + column] * weights.data()[index];
            }
            output[row * columns + column] = value;
        }
    }
    Tensor::new(vec![output_rows, columns], output)
}

fn repeat_frames(input: &Tensor, factor: usize) -> Result<Tensor, TensorError> {
    if input.shape().len() != 2 || factor == 0 {
        return Err(TensorError::Invalid("invalid repeat shape".to_owned()));
    }
    let rows = input.shape()[0];
    let columns = input.shape()[1];
    let mut output = Vec::with_capacity(rows * factor * columns);
    for row in 0..rows {
        for _ in 0..factor {
            output.extend_from_slice(&input.data()[row * columns..(row + 1) * columns]);
        }
    }
    Tensor::new(vec![rows * factor, columns], output)
}

fn truncate_rows(input: &Tensor, rows: usize) -> Result<Tensor, TensorError> {
    if input.shape().len() != 2 || rows > input.shape()[0] {
        return Err(TensorError::Invalid(
            "row truncation is out of range".to_owned(),
        ));
    }
    let columns = input.shape()[1];
    Tensor::new(vec![rows, columns], input.data()[..rows * columns].to_vec())
}

fn pad_or_truncate_channels(input: &Tensor, columns: usize) -> Result<Tensor, TensorError> {
    if input.shape().len() != 2 {
        return Err(TensorError::Invalid("expected a matrix".to_owned()));
    }
    let rows = input.shape()[0];
    let current = input.shape()[1];
    if current >= columns {
        return select_columns(input, 0, columns);
    }
    let mut data = vec![0.0; rows * columns];
    for row in 0..rows {
        data[row * columns..row * columns + current]
            .copy_from_slice(&input.data()[row * current..(row + 1) * current]);
    }
    Tensor::new(vec![rows, columns], data)
}

fn concat_columns(left: &Tensor, right: &Tensor) -> Result<Tensor, TensorError> {
    if left.shape().len() != 2 || right.shape().len() != 2 || left.shape()[0] != right.shape()[0] {
        return Err(TensorError::Invalid(
            "cannot concatenate tensor columns".to_owned(),
        ));
    }
    let rows = left.shape()[0];
    let left_columns = left.shape()[1];
    let right_columns = right.shape()[1];
    let mut data = Vec::with_capacity(rows * (left_columns + right_columns));
    for row in 0..rows {
        data.extend_from_slice(&left.data()[row * left_columns..(row + 1) * left_columns]);
        data.extend_from_slice(&right.data()[row * right_columns..(row + 1) * right_columns]);
    }
    Tensor::new(vec![rows, left_columns + right_columns], data)
}

fn linear_named(
    input: &Tensor,
    weights: &TinyAsrWeights,
    prefix: &str,
) -> Result<Tensor, TensorError> {
    let weight = load_tensor(weights, &format!("{prefix}.weight"))?;
    let bias = load_optional_tensor(weights, &format!("{prefix}.bias"))?;
    linear_tensor(input, &weight, bias.as_ref())
}

fn feed_forward(
    input: &Tensor,
    weights: &TinyAsrWeights,
    prefix: &str,
) -> Result<Tensor, TensorError> {
    let hidden = linear_named(input, weights, &format!("{prefix}.in_proj"))?;
    let activated = map(&hidden, |value| swoosh(value, true))?;
    let output = linear_named(&activated, weights, &format!("{prefix}.out_proj"))?;
    add(input, &output)
}

fn attention(
    input: &Tensor,
    positions: &Tensor,
    weights: &TinyAsrWeights,
    prefix: &str,
    num_heads: usize,
    query_dim: usize,
    pos_head_dim: usize,
) -> Result<Vec<Tensor>, TensorError> {
    let qkv = linear_named(input, weights, &format!("{prefix}.in_proj"))?;
    let position = linear_named(positions, weights, &format!("{prefix}.linear_pos"))?;
    let query = select_columns(&qkv, 0, num_heads * query_dim)?;
    let key = select_columns(&qkv, num_heads * query_dim, num_heads * query_dim)?;
    let relative = select_columns(&qkv, 2 * num_heads * query_dim, num_heads * pos_head_dim)?;
    let frames = input.shape()[0];
    let mut output = Vec::with_capacity(num_heads);
    for head in 0..num_heads {
        let query = select_columns(&query, head * query_dim, query_dim)?;
        let key = select_columns(&key, head * query_dim, query_dim)?;
        let relative = select_columns(&relative, head * pos_head_dim, pos_head_dim)?;
        let position = select_columns(&position, head * pos_head_dim, pos_head_dim)?;
        let scores = matmul(&query, &key, true)?;
        let offsets = matmul(&relative, &position, true)?;
        let mut gathered = vec![0.0; frames * frames];
        for query_index in 0..frames {
            for key_index in 0..frames {
                let source = frames - 1 - query_index + key_index;
                gathered[query_index * frames + key_index] =
                    offsets.data()[query_index * (2 * frames - 1) + source];
            }
        }
        let scores = add(&scores, &Tensor::new(vec![frames, frames], gathered)?)?;
        output.push(softmax(&scores)?);
    }
    Ok(output)
}

fn attend(
    weights: &[Tensor],
    values: &Tensor,
    num_heads: usize,
    value_dim: usize,
) -> Result<Tensor, TensorError> {
    let frames = values.shape()[0];
    let mut output = vec![0.0; frames * num_heads * value_dim];
    for head in 0..num_heads {
        let values = select_columns(values, head * value_dim, value_dim)?;
        let attended = matmul(&weights[head], &values, false)?;
        for row in 0..frames {
            for column in 0..value_dim {
                output[row * num_heads * value_dim + head * value_dim + column] =
                    attended.data()[row * value_dim + column];
            }
        }
    }
    Tensor::new(vec![frames, num_heads * value_dim], output)
}

fn convolution_module(
    input: &Tensor,
    weights: &TinyAsrWeights,
    prefix: &str,
) -> Result<Tensor, TensorError> {
    let joined = linear_named(input, weights, &format!("{prefix}.in_proj"))?;
    let channels = joined.shape()[1] / 2;
    let value = select_columns(&joined, 0, channels)?;
    let gate = select_columns(&joined, channels, channels)?;
    let value = map2(&value, &gate, |value, gate| value * sigmoid(gate))?;
    let causal_weight = load_tensor(
        weights,
        &format!("{prefix}.depthwise_conv.causal_conv.weight"),
    )?;
    let causal_bias = load_optional_tensor(
        weights,
        &format!("{prefix}.depthwise_conv.causal_conv.bias"),
    )?;
    let causal = depthwise(&value, &causal_weight, causal_bias.as_ref(), true)?;
    let chunk_weight = load_tensor(
        weights,
        &format!("{prefix}.depthwise_conv.chunkwise_conv.weight"),
    )?;
    let chunk_bias = load_optional_tensor(
        weights,
        &format!("{prefix}.depthwise_conv.chunkwise_conv.bias"),
    )?;
    let chunk = depthwise(&value, &chunk_weight, chunk_bias.as_ref(), false)?;
    let edge = load_tensor(
        weights,
        &format!("{prefix}.depthwise_conv.chunkwise_conv_scale"),
    )?;
    let frames = input.shape()[0];
    let kernel = edge.shape()[2];
    let mut scaled = vec![0.0; frames * channels];
    for frame in 0..frames {
        for channel in 0..channels {
            let (left, right) = edge_values(&edge, frame, channel, frames, kernel);
            scaled[frame * channels + channel] =
                chunk.data()[frame * channels + channel] * (1.0 + left + right);
        }
    }
    let combined = add(&causal, &Tensor::new(vec![frames, channels], scaled)?)?;
    let activated = map(&combined, |value| swoosh(value, false))?;
    let output = linear_named(&activated, weights, &format!("{prefix}.out_proj"))?;
    add(input, &output)
}

fn edge_values(
    edge: &Tensor,
    frame: usize,
    channel: usize,
    frames: usize,
    kernel: usize,
) -> (f32, f32) {
    let channels = edge.shape()[1];
    let at = |side: usize, index: usize| edge.data()[(side * channels + channel) * kernel + index];
    if frames <= kernel {
        (at(0, frame), at(1, kernel - frames + frame))
    } else {
        let left = if frame < kernel { at(0, frame) } else { 0.0 };
        let right = if frame >= frames - kernel {
            at(1, frame - (frames - kernel))
        } else {
            0.0
        };
        (left, right)
    }
}

fn depthwise(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    causal: bool,
) -> Result<Tensor, TensorError> {
    if input.shape().len() != 2 || weight.shape().len() != 3 || weight.shape()[1] != 1 {
        return Err(TensorError::Invalid("invalid depthwise shapes".to_owned()));
    }
    let frames = input.shape()[0];
    let channels = input.shape()[1];
    let kernel = weight.shape()[2];
    if weight.shape()[0] != channels {
        return Err(TensorError::Invalid(
            "depthwise channel mismatch".to_owned(),
        ));
    }
    if bias.is_some_and(|tensor| tensor.data().len() != channels) {
        return Err(TensorError::Invalid(
            "depthwise bias length mismatch".to_owned(),
        ));
    }
    let padding = if causal { kernel - 1 } else { kernel / 2 };
    let mut output = vec![0.0; frames * channels];
    for frame in 0..frames {
        for channel in 0..channels {
            let mut value = bias.map(|tensor| tensor.data()[channel]).unwrap_or(0.0);
            for tap in 0..kernel {
                let source = frame as isize + tap as isize - padding as isize;
                if source < 0 || source >= frames as isize {
                    continue;
                }
                value += input.data()[source as usize * channels + channel]
                    * weight.data()[channel * kernel + tap];
            }
            output[frame * channels + channel] = value;
        }
    }
    Tensor::new(vec![frames, channels], output)
}

fn apply_norm(
    input: &Tensor,
    weights: &TinyAsrWeights,
    prefix: &str,
) -> Result<Tensor, TensorError> {
    let bias = load_tensor(weights, &format!("{prefix}.bias"))?;
    let log_scale = load_tensor(weights, &format!("{prefix}.log_scale"))?;
    let mut output = input.clone();
    apply_bias_norm(&mut output, &bias, log_scale.data()[0])?;
    Ok(output)
}

fn residual_scale(
    original: &Tensor,
    current: &Tensor,
    scale: &Tensor,
) -> Result<Tensor, TensorError> {
    let difference = subtract(current, original)?;
    let scaled = scale_channels(&difference, scale)?;
    add(original, &scaled)
}

fn scale_channels(input: &Tensor, scale: &Tensor) -> Result<Tensor, TensorError> {
    if input.shape().len() != 2 || scale.data().len() != input.shape()[1] {
        return Err(TensorError::Invalid(
            "channel scale shape mismatch".to_owned(),
        ));
    }
    let rows = input.shape()[0];
    let columns = input.shape()[1];
    let mut output = input.data().to_vec();
    for row in 0..rows {
        for column in 0..columns {
            output[row * columns + column] *= scale.data()[column];
        }
    }
    Tensor::new(vec![rows, columns], output)
}

pub(crate) fn select_columns(
    input: &Tensor,
    start: usize,
    width: usize,
) -> Result<Tensor, TensorError> {
    if input.shape().len() != 2 || start + width > input.shape()[1] {
        return Err(TensorError::Invalid(format!(
            "column selection start={start} width={width} exceeds shape {:?}",
            input.shape()
        )));
    }
    let rows = input.shape()[0];
    let columns = input.shape()[1];
    let mut output = Vec::with_capacity(rows * width);
    for row in 0..rows {
        output
            .extend_from_slice(&input.data()[row * columns + start..row * columns + start + width]);
    }
    Tensor::new(vec![rows, width], output)
}

pub(crate) fn matmul(
    left: &Tensor,
    right: &Tensor,
    transpose_right: bool,
) -> Result<Tensor, TensorError> {
    if left.shape().len() != 2 || right.shape().len() != 2 {
        return Err(TensorError::Invalid("matmul expects matrices".to_owned()));
    }
    let rows = left.shape()[0];
    let inner = left.shape()[1];
    let (right_inner, columns) = if transpose_right {
        (right.shape()[1], right.shape()[0])
    } else {
        (right.shape()[0], right.shape()[1])
    };
    if inner != right_inner {
        return Err(TensorError::Invalid(
            "matmul inner dimensions differ".to_owned(),
        ));
    }
    let mut output = vec![0.0; rows * columns];
    for row in 0..rows {
        for column in 0..columns {
            let mut value = 0.0;
            for index in 0..inner {
                let right_value = if transpose_right {
                    right.data()[column * inner + index]
                } else {
                    right.data()[index * columns + column]
                };
                value += left.data()[row * inner + index] * right_value;
            }
            output[row * columns + column] = value;
        }
    }
    Tensor::new(vec![rows, columns], output)
}

fn softmax(input: &Tensor) -> Result<Tensor, TensorError> {
    if input.shape().len() != 2 {
        return Err(TensorError::Invalid("softmax expects a matrix".to_owned()));
    }
    let rows = input.shape()[0];
    let columns = input.shape()[1];
    let mut output = vec![0.0; rows * columns];
    for row in 0..rows {
        let values = &input.data()[row * columns..(row + 1) * columns];
        let maximum = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0;
        for (index, value) in values.iter().enumerate() {
            let exponential = (value - maximum).exp();
            output[row * columns + index] = exponential;
            sum += exponential;
        }
        for value in &mut output[row * columns..(row + 1) * columns] {
            *value /= sum;
        }
    }
    Tensor::new(vec![rows, columns], output)
}

pub(crate) fn add(left: &Tensor, right: &Tensor) -> Result<Tensor, TensorError> {
    if left.shape() != right.shape() {
        return Err(TensorError::Invalid("tensor shapes differ".to_owned()));
    }
    let data = left
        .data()
        .iter()
        .zip(right.data())
        .map(|(left, right)| left + right)
        .collect();
    Tensor::new(left.shape().to_vec(), data)
}

fn subtract(left: &Tensor, right: &Tensor) -> Result<Tensor, TensorError> {
    if left.shape() != right.shape() {
        return Err(TensorError::Invalid("tensor shapes differ".to_owned()));
    }
    let data = left
        .data()
        .iter()
        .zip(right.data())
        .map(|(left, right)| left - right)
        .collect();
    Tensor::new(left.shape().to_vec(), data)
}

pub(crate) fn map(input: &Tensor, function: impl Fn(f32) -> f32) -> Result<Tensor, TensorError> {
    Tensor::new(
        input.shape().to_vec(),
        input.data().iter().copied().map(function).collect(),
    )
}

pub(crate) fn map2(
    left: &Tensor,
    right: &Tensor,
    function: impl Fn(f32, f32) -> f32,
) -> Result<Tensor, TensorError> {
    if left.shape() != right.shape() {
        return Err(TensorError::Invalid("tensor shapes differ".to_owned()));
    }
    let data = left
        .data()
        .iter()
        .zip(right.data())
        .map(|(left, right)| function(*left, *right))
        .collect();
    Tensor::new(left.shape().to_vec(), data)
}

pub(crate) fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positions_match_reference() {
        let positions = positions(9, 48).unwrap();
        let expected = [
            0.820701, -0.571358, 0.347100, -0.937828, -0.250971, -0.967995, -0.759043, -0.651040,
        ];
        for (actual, expected) in positions.data()[..8].iter().zip(expected) {
            assert!((actual - expected).abs() <= 0.00001);
        }
    }

    #[test]
    fn matmul_supports_transpose() {
        let left = Tensor::new(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let right = Tensor::new(vec![2, 2], vec![1.0, 0.0, 0.0, 1.0]).unwrap();
        assert_eq!(
            matmul(&left, &right, false).unwrap().data(),
            &[1.0, 2.0, 3.0, 4.0]
        );
        assert_eq!(
            matmul(&left, &right, true).unwrap().data(),
            &[1.0, 2.0, 3.0, 4.0]
        );
    }

    #[test]
    fn softmax_normalizes_rows() {
        let input = Tensor::new(vec![1, 2], vec![0.0, 0.0]).unwrap();
        assert_eq!(softmax(&input).unwrap().data(), &[0.5, 0.5]);
    }
}
