#![forbid(unsafe_code)]

use crate::audio::{TinyAsrFeatureExtractor, TinyAsrFeatures};
use crate::tensor::TensorError;

pub const MAX_CORE_SAMPLES: usize = 24 * 16_000;
pub const OVERLAP_SAMPLES: usize = 16_000;
const MIN_CHUNK_SAMPLES: usize = 2_480;
const ENERGY_WINDOW_SAMPLES: usize = 1_600;
const ENERGY_SEARCH_START_SAMPLES: usize = 18 * 16_000;
const ENERGY_SEARCH_END_SAMPLES: usize = 24 * 16_000;
const SILENCE_THRESHOLD: f32 = 1e-5;
const MAX_STITCH_WORDS: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioChunk {
    pub start: usize,
    pub end: usize,
}

pub fn plan_chunks(pcm: &[f32]) -> Vec<AudioChunk> {
    if pcm.is_empty() {
        return Vec::new();
    }
    let mut chunks = Vec::new();
    let mut core_start = 0usize;
    while core_start < pcm.len() {
        let remaining = pcm.len() - core_start;
        let core_end = if remaining <= MAX_CORE_SAMPLES {
            pcm.len()
        } else {
            choose_core_end(pcm, core_start)
        };
        let start = if chunks.is_empty() {
            0
        } else {
            core_start.saturating_sub(OVERLAP_SAMPLES)
        };
        chunks.push(AudioChunk {
            start,
            end: core_end,
        });
        core_start = core_end;
    }
    chunks
}

fn choose_core_end(pcm: &[f32], core_start: usize) -> usize {
    let search_start = core_start + ENERGY_SEARCH_START_SAMPLES;
    let search_end = (core_start + ENERGY_SEARCH_END_SAMPLES).min(pcm.len());
    let mut best_index = 0usize;
    let mut best_energy = f32::INFINITY;
    for (index, window) in pcm[search_start..search_end]
        .chunks(ENERGY_WINDOW_SAMPLES)
        .enumerate()
    {
        if window.is_empty() {
            continue;
        }
        let energy = window.iter().map(|sample| sample * sample).sum::<f32>() / window.len() as f32;
        if energy < best_energy {
            best_energy = energy;
            best_index = index;
        }
    }
    let candidate = search_start + best_index * ENERGY_WINDOW_SAMPLES + ENERGY_WINDOW_SAMPLES / 2;
    candidate.clamp(
        core_start + MIN_CHUNK_SAMPLES,
        (core_start + MAX_CORE_SAMPLES).min(pcm.len()),
    )
}

pub fn transcribe<F>(
    pcm: &[f32],
    features: &TinyAsrFeatures,
    extractor: &TinyAsrFeatureExtractor,
    mut transcribe_chunk: F,
) -> Result<String, TensorError>
where
    F: FnMut(&TinyAsrFeatures) -> Result<String, TensorError>,
{
    let chunks = plan_chunks(pcm);
    let mut words = Vec::new();
    for chunk in chunks {
        if !pcm[chunk.start..chunk.end]
            .iter()
            .any(|sample| sample.abs() > SILENCE_THRESHOLD)
        {
            continue;
        }
        let chunk_features = if chunk.start == 0 && chunk.end == pcm.len() {
            features.clone()
        } else {
            extractor
                .extract(&pcm[chunk.start..chunk.end])
                .map_err(|error| TensorError::Invalid(error.to_string()))?
        };
        let text = transcribe_chunk(&chunk_features)?;
        append_stitched(&mut words, &text);
    }
    Ok(words.join(" "))
}

fn append_stitched(output: &mut Vec<String>, text: &str) {
    let current: Vec<String> = text.split_whitespace().map(str::to_owned).collect();
    if current.is_empty() {
        return;
    }
    let max_overlap = output.len().min(current.len()).min(MAX_STITCH_WORDS);
    let mut overlap = 0usize;
    for candidate in (1..=max_overlap).rev() {
        let matches = output[output.len() - candidate..]
            .iter()
            .zip(&current[..candidate])
            .all(|(left, right)| normalized_word(left) == normalized_word(right));
        if matches {
            overlap = candidate;
            break;
        }
    }
    output.extend(current[overlap..].iter().cloned());
}

fn normalized_word(word: &str) -> String {
    word.chars()
        .filter(|character| character.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks_have_bounded_length_and_left_overlap() {
        let pcm = vec![0.1; MAX_CORE_SAMPLES * 2 + 1000];
        let chunks = plan_chunks(&pcm);
        assert!(chunks.len() >= 2);
        assert_eq!(chunks.first().unwrap().start, 0);
        assert_eq!(chunks.last().unwrap().end, pcm.len());
        for pair in chunks.windows(2) {
            assert_eq!(pair[1].start, pair[0].end - OVERLAP_SAMPLES);
        }
        for chunk in chunks {
            assert!(chunk.end > chunk.start);
            assert!(chunk.end - chunk.start <= MAX_CORE_SAMPLES + OVERLAP_SAMPLES);
        }
    }

    #[test]
    fn stitching_removes_normalized_overlap() {
        let mut words = vec!["Hello".to_owned(), "world".to_owned()];
        append_stitched(&mut words, "world, again");
        assert_eq!(words.join(" "), "Hello world again");
        append_stitched(&mut words, "world again");
        assert_eq!(words.join(" "), "Hello world again");
    }

    #[test]
    fn short_input_uses_the_supplied_features() {
        let pcm = vec![0.1; 1600];
        let extractor = TinyAsrFeatureExtractor::new();
        let features = extractor.extract(&pcm).unwrap();
        let mut calls = 0;
        let text = transcribe(&pcm, &features, &extractor, |_| {
            calls += 1;
            Ok("hello world".to_owned())
        })
        .unwrap();
        assert_eq!(calls, 1);
        assert_eq!(text, "hello world");
    }

    #[test]
    fn silent_input_produces_no_text() {
        let pcm = vec![0.0; MAX_CORE_SAMPLES + 1000];
        let extractor = TinyAsrFeatureExtractor::new();
        let features = extractor.extract(&pcm).unwrap();
        let text = transcribe(&pcm, &features, &extractor, |_| {
            panic!("silent chunks must not be transcribed")
        })
        .unwrap();
        assert!(text.is_empty());
    }
}
