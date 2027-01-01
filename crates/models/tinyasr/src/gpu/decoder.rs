#![forbid(unsafe_code)]

use metal::nn::{Device, Encoder};

use super::{
    add, add_bias, grouped_decoder_conv, linear, matmul, multiply, scale_scalar, select_rows,
    unary, GpuTensor, GpuWeights, OP_SIGMOID, OP_TANH,
};
use crate::config::TinyAsrConfig;
use crate::encoder::decoder::{allowed_token_ids, argmax};
use crate::encoder::layer::runtime_usize;
use crate::tensor::TensorError;

#[derive(Clone)]
struct LstmState {
    hidden: GpuTensor,
    cell: GpuTensor,
}

fn predict(
    encoder: &Encoder<'_>,
    weights: &GpuWeights,
    context: &[u32],
    state: Option<LstmState>,
    language: usize,
) -> Result<(GpuTensor, Option<LstmState>), TensorError> {
    let embedding = weights.get("decoder.embedding.weight")?;
    let embedded = select_rows(encoder, embedding, context)?;
    let convolution = weights.get("decoder.conv.weight")?;
    let mut last = grouped_decoder_conv(encoder, &embedded, convolution)?;
    let mut next_state = state;
    if weights.optional("decoder.lstm.weight_ih_l0").is_some() {
        let state = match next_state.clone() {
            Some(state) => state,
            None => LstmState {
                hidden: GpuTensor::empty(encoder.device(), vec![1, embedding.cols()])?,
                cell: GpuTensor::empty(encoder.device(), vec![1, embedding.cols()])?,
            },
        };
        let last_embedding = select_rows(encoder, embedding, &[context[context.len() - 1]])?;
        let input_weight = weights.get("decoder.lstm.weight_ih_l0")?;
        let recurrent_weight = weights.get("decoder.lstm.weight_hh_l0")?;
        let input_bias = weights.get("decoder.lstm.bias_ih_l0")?;
        let recurrent_bias = weights.get("decoder.lstm.bias_hh_l0")?;
        let hidden_state = state.hidden.clone();
        let mut gate = matmul(encoder, &last_embedding, input_weight, true)?;
        gate = add(
            &gate,
            &matmul(encoder, &hidden_state, recurrent_weight, true)?,
            encoder,
        )?;
        gate = add_bias(encoder, &gate, input_bias)?;
        gate = add_bias(encoder, &gate, recurrent_bias)?;
        let hidden_size = gate.cols() / 4;
        let input_gate = super::select_columns(encoder, &gate, 0, hidden_size)?;
        let forget_gate = super::select_columns(encoder, &gate, hidden_size, hidden_size)?;
        let candidate = super::select_columns(encoder, &gate, 2 * hidden_size, hidden_size)?;
        let output_gate = super::select_columns(encoder, &gate, 3 * hidden_size, hidden_size)?;
        let forget = unary(encoder, OP_SIGMOID, &forget_gate, 0.0)?;
        let input = unary(encoder, OP_SIGMOID, &input_gate, 0.0)?;
        let candidate = unary(encoder, OP_TANH, &candidate, 0.0)?;
        let previous_state = state.cell.clone();
        let previous = multiply(&previous_state, &forget, encoder)?;
        let candidate = multiply(&input, &candidate, encoder)?;
        let cell = add(&previous, &candidate, encoder)?;
        let output = unary(encoder, OP_SIGMOID, &output_gate, 0.0)?;
        let candidate = unary(encoder, OP_TANH, &cell, 0.0)?;
        let hidden = multiply(&output, &candidate, encoder)?;
        let projection = linear(
            encoder,
            &hidden,
            weights.get("decoder.lstm_proj.weight")?,
            weights.optional("decoder.lstm_proj.bias"),
        )?;
        let gate_scale = weights.scalar("decoder.lstm_gate_m.g")?;
        let projection = scale_scalar(encoder, &projection, gate_scale)?;
        last = add(&last, &projection, encoder)?;
        next_state = Some(LstmState { hidden, cell });
    }
    if let Some(language_embedding) = weights.optional("lang_dec.weight") {
        let language_embedding = select_rows(encoder, language_embedding, &[language as u32])?;
        last = add(&last, &language_embedding, encoder)?;
    }
    let prediction = linear(
        encoder,
        &last,
        weights.get("joiner.decoder_proj.weight")?,
        weights.optional("joiner.decoder_proj.bias"),
    )?;
    Ok((prediction, next_state))
}

fn argmax_allowed(values: &[f32], ids: &[u32]) -> usize {
    let mut best = ids[0] as usize;
    for &id in &ids[1..] {
        let index = id as usize;
        if values[index] > values[best] {
            best = index;
        }
    }
    best
}

pub(super) fn decode(
    device: &Device,
    weights: &GpuWeights,
    config: &TinyAsrConfig,
    encoded: &GpuTensor,
    language: usize,
    tokens: &[String],
) -> Result<String, TensorError> {
    if encoded.read()?.iter().any(|value| !value.is_finite()) {
        return Err(TensorError::Invalid(
            "encoder output contains non-finite values".to_owned(),
        ));
    }
    if weights.optional("decoder.conv2_dw.weight").is_some() {
        return Err(TensorError::Invalid(
            "decoder.conv2 is not supported yet".to_owned(),
        ));
    }
    let ids = allowed_token_ids(config, tokens, language)?;
    let context_size = runtime_usize(config, "context")?;
    let mut context = vec![0; context_size];
    let encoder = device.encode()?;
    let encoded = linear(
        &encoder,
        encoded,
        weights.get("joiner.encoder_proj.weight")?,
        weights.optional("joiner.encoder_proj.bias"),
    )?;
    let (mut prediction, mut state) = predict(&encoder, weights, &context, None, language)?;
    encoder.finish()?;

    let mut index = 0usize;
    let mut run = 0usize;
    let mut emitted = Vec::new();
    while index < encoded.rows() {
        let encoder = device.encode()?;
        let encoded_row = select_rows(&encoder, &encoded, &[index as u32])?;
        let joint = add(&encoded_row, &prediction, &encoder)?;
        let joint = unary(&encoder, OP_TANH, &joint, 0.0)?;
        let logits = linear(
            &encoder,
            &joint,
            weights.get("joiner.output_linear.weight")?,
            weights.optional("joiner.output_linear.bias"),
        )?;
        let duration = linear(
            &encoder,
            &joint,
            weights.get("joiner.duration_linear.weight")?,
            weights.optional("joiner.duration_linear.bias"),
        )?;
        encoder.finish()?;
        let logits = logits.read()?;
        let duration_values = duration.read()?;
        let choice = argmax_allowed(&logits, &ids);
        let token = ids[choice];
        let mut step;
        if token != 0 {
            emitted.push(token);
            context.remove(0);
            context.push(token);
            let encoder = device.encode()?;
            let predicted = predict(&encoder, weights, &context, state, language)?;
            encoder.finish()?;
            prediction = predicted.0;
            state = predicted.1;
        }
        if token == 0 {
            step = 1 + argmax(&duration_values[1..]);
            run = 0;
        } else {
            step = argmax(&duration_values);
            if step == 0 {
                run += 1;
            } else {
                run = 0;
            }
            if run >= 5 {
                step = 1;
                run = 0;
            }
        }
        index += step;
    }
    let mut text = emitted
        .iter()
        .map(|id| tokens[*id as usize].as_str())
        .collect::<String>();
    text = text.replace('▁', " ");
    Ok(text.trim().to_owned())
}
