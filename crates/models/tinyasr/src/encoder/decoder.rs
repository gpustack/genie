#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use super::layer::{add, map, map2, matmul, runtime_usize, select_columns, sigmoid};
use super::{linear_tensor, load_optional_tensor};
use crate::tensor::{Tensor, TensorError};
use crate::weights::TinyAsrWeights;

struct DecoderWeights {
    tensors: BTreeMap<String, Tensor>,
}

impl DecoderWeights {
    fn load(weights: &TinyAsrWeights, ids: &[u32]) -> Result<Self, TensorError> {
        let names = [
            "decoder.embedding.weight",
            "decoder.conv.weight",
            "decoder.lstm.weight_ih_l0",
            "decoder.lstm.weight_hh_l0",
            "decoder.lstm.bias_ih_l0",
            "decoder.lstm.bias_hh_l0",
            "decoder.lstm_proj.weight",
            "decoder.lstm_proj.bias",
            "decoder.lstm_gate_m.g",
            "joiner.encoder_proj.weight",
            "joiner.encoder_proj.bias",
            "joiner.decoder_proj.weight",
            "joiner.decoder_proj.bias",
            "joiner.output_linear.weight",
            "joiner.output_linear.bias",
            "joiner.duration_linear.weight",
            "joiner.duration_linear.bias",
            "lang_dec.weight",
        ];
        let mut tensors = BTreeMap::new();
        for name in names {
            if let Some(tensor) = load_optional_tensor(weights, name)? {
                tensors.insert(name.to_owned(), tensor);
            }
        }
        for required in [
            "decoder.embedding.weight",
            "decoder.conv.weight",
            "decoder.lstm.weight_ih_l0",
            "decoder.lstm.weight_hh_l0",
            "decoder.lstm.bias_ih_l0",
            "decoder.lstm.bias_hh_l0",
            "decoder.lstm_proj.weight",
            "decoder.lstm_gate_m.g",
            "joiner.encoder_proj.weight",
            "joiner.decoder_proj.weight",
            "joiner.output_linear.weight",
            "joiner.duration_linear.weight",
        ] {
            if !tensors.contains_key(required) {
                return Err(TensorError::MissingTensor(required.to_owned()));
            }
        }
        let output_weight = tensors
            .get("joiner.output_linear.weight")
            .ok_or_else(|| TensorError::MissingTensor("joiner.output_linear.weight".to_owned()))?;
        tensors.insert(
            "joiner.output_linear.weight".to_owned(),
            select_rows(output_weight, ids)?,
        );
        if let Some(bias) = tensors.get("joiner.output_linear.bias").cloned() {
            tensors.insert(
                "joiner.output_linear.bias".to_owned(),
                select_rows(&bias, ids)?,
            );
        }
        Ok(Self { tensors })
    }

    fn get(&self, name: &str) -> Result<&Tensor, TensorError> {
        self.tensors
            .get(name)
            .ok_or_else(|| TensorError::MissingTensor(name.to_owned()))
    }

    fn optional(&self, name: &str) -> Option<&Tensor> {
        self.tensors.get(name)
    }

    fn linear(&self, input: &Tensor, prefix: &str) -> Result<Tensor, TensorError> {
        let weight = self.get(&format!("{prefix}.weight"))?;
        let bias = self.optional(&format!("{prefix}.bias"));
        linear_tensor(input, weight, bias)
    }

    fn predict(
        &self,
        context: &[u32],
        state: Option<LstmState>,
        language: usize,
    ) -> Result<(Tensor, Option<LstmState>), TensorError> {
        let embedding = self.get("decoder.embedding.weight")?;
        let embedded = select_rows(embedding, context)?;
        let convolution = self.get("decoder.conv.weight")?;
        let mut last = grouped_decoder_convolution(&embedded, convolution)?;
        let mut next_state = state;
        if self.optional("decoder.lstm.weight_ih_l0").is_some() {
            let state = next_state.clone().unwrap_or(LstmState {
                hidden: vec![0.0; embedding.shape()[1]],
                cell: vec![0.0; embedding.shape()[1]],
            });
            let last_embedding = select_rows(embedding, &[context[context.len() - 1]])?;
            let input_weight = self.get("decoder.lstm.weight_ih_l0")?;
            let recurrent_weight = self.get("decoder.lstm.weight_hh_l0")?;
            let input_bias = self.get("decoder.lstm.bias_ih_l0")?;
            let recurrent_bias = self.get("decoder.lstm.bias_hh_l0")?;
            let hidden_state = Tensor::new(vec![1, state.hidden.len()], state.hidden.clone())?;
            let mut gate = matmul(&last_embedding, input_weight, true)?;
            gate = add(&gate, &matmul(&hidden_state, recurrent_weight, true)?)?;
            gate = add_bias(&gate, input_bias)?;
            gate = add_bias(&gate, recurrent_bias)?;
            let hidden_size = gate.shape()[1] / 4;
            let input_gate = select_columns(&gate, 0, hidden_size)?;
            let forget_gate = select_columns(&gate, hidden_size, hidden_size)?;
            let candidate = select_columns(&gate, 2 * hidden_size, hidden_size)?;
            let output_gate = select_columns(&gate, 3 * hidden_size, hidden_size)?;
            let forget = map(&forget_gate, sigmoid)?;
            let input = map(&input_gate, sigmoid)?;
            let candidate = map(&candidate, |value| value.tanh())?;
            let previous_state = Tensor::new(vec![1, state.cell.len()], state.cell.clone())?;
            let previous = map2(&previous_state, &forget, |cell, forget| cell * forget)?;
            let candidate = map2(&input, &candidate, |input, candidate| input * candidate)?;
            let cell = add(&previous, &candidate)?;
            let hidden = map2(
                &map(&output_gate, sigmoid)?,
                &map(&cell, |value| value.tanh())?,
                |output, candidate| output * candidate,
            )?;
            let projection = self.linear(&hidden, "decoder.lstm_proj")?;
            let gate_scale = self.get("decoder.lstm_gate_m.g")?;
            last = add(&last, &scale_tensor(&projection, gate_scale.data()[0])?)?;
            next_state = Some(LstmState {
                hidden: hidden.data().to_vec(),
                cell: cell.data().to_vec(),
            });
        }
        if let Some(language_embedding) = self.optional("lang_dec.weight") {
            let language_embedding = select_rows(language_embedding, &[language as u32])?;
            last = add(&last, &language_embedding)?;
        }
        let prediction = self.linear(&last, "joiner.decoder_proj")?;
        Ok((prediction, next_state))
    }
}

#[derive(Clone)]
struct LstmState {
    hidden: Vec<f32>,
    cell: Vec<f32>,
}

pub fn transcribe(
    weights: &TinyAsrWeights,
    config: &crate::config::TinyAsrConfig,
    features: &crate::audio::TinyAsrFeatures,
    language: usize,
    tokens: &[String],
) -> Result<String, TensorError> {
    if let Some(text) = crate::gpu::transcribe(weights, config, features, language, tokens)? {
        return Ok(text);
    }
    let encoded = super::layer::encode(weights, config, features, language)?;
    decode(weights, config, &encoded, language, tokens)
}

pub fn transcribe_pcm(
    pcm: &[f32],
    features: &crate::audio::TinyAsrFeatures,
    extractor: &crate::audio::TinyAsrFeatureExtractor,
    weights: &TinyAsrWeights,
    config: &crate::config::TinyAsrConfig,
    language: usize,
    tokens: &[String],
) -> Result<String, TensorError> {
    if let Some(runtime) = crate::gpu::GpuRuntime::open(weights)? {
        return crate::long_form::transcribe(pcm, features, extractor, |chunk_features| {
            runtime.transcribe(config, chunk_features, language, tokens)
        });
    }
    crate::long_form::transcribe(pcm, features, extractor, |chunk_features| {
        let encoded = super::layer::encode(weights, config, chunk_features, language)?;
        decode(weights, config, &encoded, language, tokens)
    })
}

pub fn decode(
    weights: &TinyAsrWeights,
    config: &crate::config::TinyAsrConfig,
    encoded: &Tensor,
    language: usize,
    tokens: &[String],
) -> Result<String, TensorError> {
    if encoded.data().iter().any(|value| !value.is_finite()) {
        return Err(TensorError::Invalid(
            "encoder output contains non-finite values".to_owned(),
        ));
    }
    if weights.tensor("decoder.conv2_dw.weight").is_some() {
        return Err(TensorError::Invalid(
            "decoder.conv2 is not supported yet".to_owned(),
        ));
    }
    let ids = allowed_token_ids(config, tokens, language)?;
    let decoder = DecoderWeights::load(weights, &ids)?;
    let encoded = decoder.linear(encoded, "joiner.encoder_proj")?;
    let context_size = runtime_usize(config, "context")?;
    let mut context = vec![0; context_size];
    let (mut prediction, mut state) = decoder.predict(&context, None, language)?;
    let mut index = 0;
    let mut run = 0;
    let mut emitted = Vec::new();
    while index < encoded.shape()[0] {
        let joint = map(
            &add(&select_rows(&encoded, &[index as u32])?, &prediction)?,
            |value| value.tanh(),
        )?;
        let logits = decoder.linear(&joint, "joiner.output_linear")?;
        let choice = argmax(logits.data());
        let token = ids[choice];
        let duration = decoder.linear(&joint, "joiner.duration_linear")?;
        let mut step;
        if token != 0 {
            emitted.push(token);
            context.remove(0);
            context.push(token);
            let predicted = decoder.predict(&context, state, language)?;
            prediction = predicted.0;
            state = predicted.1;
        }
        if token == 0 {
            step = 1 + argmax(&duration.data()[1..]);
            run = 0;
        } else {
            step = argmax(duration.data());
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

pub(crate) fn allowed_token_ids(
    config: &crate::config::TinyAsrConfig,
    tokens: &[String],
    language: usize,
) -> Result<Vec<u32>, TensorError> {
    let languages = config
        .language_count()
        .map_err(|error| TensorError::Invalid(error.to_string()))?;
    if language >= languages {
        return Err(TensorError::Invalid(
            "language index is out of range".to_owned(),
        ));
    }
    let shared = runtime_usize(config, "shared")?;
    let language_size = runtime_usize(config, "lang_size")?;
    let first_block_all = config
        .runtime_config
        .get("first_block_all")
        .copied()
        .unwrap_or(1);
    let first = if first_block_all != 0 || language == 0 {
        shared + language_size
    } else {
        shared
    };
    let mut ids: Vec<u32> = (0..first as u32).collect();
    if language > 0 {
        let start = shared + language * language_size;
        ids.extend((start..start + language_size).map(|id| id as u32));
    }
    let mut all_own = std::collections::BTreeSet::new();
    let mut current_own = std::collections::BTreeSet::new();
    for index in 0..languages {
        if let Some(own) = config.text_config.get(&format!("lang.{index}.own")) {
            all_own.extend(own.chars());
            if index == language {
                current_own.extend(own.chars());
            }
        }
    }
    let blocked: std::collections::BTreeSet<char> =
        all_own.difference(&current_own).copied().collect();
    let mut filtered = Vec::with_capacity(ids.len());
    for id in ids {
        let piece = tokens
            .get(id as usize)
            .ok_or_else(|| TensorError::Invalid("token id is out of range".to_owned()))?;
        if !piece.chars().any(|character| blocked.contains(&character)) {
            filtered.push(id);
        }
    }
    if filtered.is_empty() {
        return Err(TensorError::Invalid("no allowed output tokens".to_owned()));
    }
    Ok(filtered)
}

fn grouped_decoder_convolution(input: &Tensor, weight: &Tensor) -> Result<Tensor, TensorError> {
    if input.shape().len() != 2
        || weight.shape().len() != 3
        || input.shape()[0] < 2
        || weight.shape()[0] != input.shape()[1]
        || weight.shape()[1] != 4
        || weight.shape()[2] != 2
    {
        return Err(TensorError::Invalid(
            "invalid decoder convolution geometry".to_owned(),
        ));
    }
    let context = input.shape()[0];
    let channels = input.shape()[1];
    let mut output = vec![0.0; (context - 1) * channels];
    for time in 0..context - 1 {
        for channel in 0..channels {
            let group = channel / 4;
            let mut value = 0.0;
            for input_channel in 0..4 {
                for tap in 0..2 {
                    value += input.data()[(time + tap) * channels + group * 4 + input_channel]
                        * weight.data()[(channel * 4 + input_channel) * 2 + tap];
                }
            }
            output[time * channels + channel] = value.max(0.0);
        }
    }
    select_rows(
        &Tensor::new(vec![context - 1, channels], output)?,
        &[(context - 2) as u32],
    )
}

fn select_rows(input: &Tensor, rows: &[u32]) -> Result<Tensor, TensorError> {
    if input.shape().len() == 1 {
        let mut data = Vec::with_capacity(rows.len());
        for row in rows {
            let row = *row as usize;
            if row >= input.data().len() {
                return Err(TensorError::Invalid(
                    "row selection is out of range".to_owned(),
                ));
            }
            data.push(input.data()[row]);
        }
        return Tensor::new(vec![rows.len()], data);
    }
    if input.shape().len() != 2 {
        return Err(TensorError::Invalid(
            "row selection expects a vector or matrix".to_owned(),
        ));
    }
    let columns = input.shape()[1];
    let mut data = Vec::with_capacity(rows.len() * columns);
    for row in rows {
        let row = *row as usize;
        if row >= input.shape()[0] {
            return Err(TensorError::Invalid(
                "row selection is out of range".to_owned(),
            ));
        }
        data.extend_from_slice(&input.data()[row * columns..(row + 1) * columns]);
    }
    Tensor::new(vec![rows.len(), columns], data)
}

fn add_bias(input: &Tensor, bias: &Tensor) -> Result<Tensor, TensorError> {
    if input.shape().len() != 2 || bias.data().len() != input.shape()[1] {
        return Err(TensorError::Invalid("bias shape mismatch".to_owned()));
    }
    let rows = input.shape()[0];
    let columns = input.shape()[1];
    let mut output = input.data().to_vec();
    for row in 0..rows {
        for column in 0..columns {
            output[row * columns + column] += bias.data()[column];
        }
    }
    Tensor::new(vec![rows, columns], output)
}

fn scale_tensor(input: &Tensor, scale: f32) -> Result<Tensor, TensorError> {
    map(input, |value| value * scale)
}

pub(crate) fn argmax(values: &[f32]) -> usize {
    let mut best = 0;
    for index in 1..values.len() {
        if values[index] > values[best] {
            best = index;
        }
    }
    best
}
