# Spec: Cohere Transcribe 2.0 and 2.0 Nano ASR Bring-Up

Status: Shipped
Type: Feature

## Summary

Onboard [`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (450M, 0.85 GiB BF16) and [`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (2B, 4.00 GiB BF16) into Genie on Apple Silicon through one shared `cohere_asr_v2` (`CohereAsrV2ForConditionalGeneration`, Apache-2.0) runtime. This feature adds pure-Rust multi-format audio decoding, exact FP32 log-Mel extraction, and disjoint quiet-point chunking in `crates/audio`, a Metal-accelerated FastConformer encoder-decoder, SentencePiece/alignment tokenizers, and dual word-timestamp runtime in `crates/models/cohere_asr_v2`, an ASR resident scheduler in `crates/engine`, OpenAI-compatible `POST /v1/audio/transcriptions` and standalone `POST /v1/audio/alignments` endpoints in `crates/server`, a `genie transcribe` CLI command in `crates/genie`, `tools/convert` dynamic quantization (`4bit-dynamic`, `5bit-dynamic`, `8bit-dynamic`) and Hugging Face Hub upload into [`gpustack/genie`](https://huggingface.co/collections/gpustack/genie), and `tools/bench` accuracy and throughput evaluation on Apple M5 Max using upstream ASR datasets.

## Motivation

Genie currently serves decoder-only LLMs, vision-language models, and non-autoregressive decision models. It has no audio ingress, no encoder-decoder speech runtime, no SentencePiece `Precompiled` Darts-trie/`ByteFallback` tokenizer, and no `/v1/audio/*` HTTP endpoints. [protocol.rs](../crates/server/src/protocol.rs) rejects `audio` inputs, and [api.rs](../crates/server/src/api.rs) serves only text, vision, and decision routes.

`CohereLabs/cohere-transcribe-2.0` and `CohereLabs/cohere-transcribe-2.0-nano` share one identical architecture (`model_type: "cohere_asr_v2"`, `architectures: ["CohereAsrV2ForConditionalGeneration"]`) and identical tensor naming:

- **Nano (450M, 0.85 GiB BF16):** 24-layer FastConformer encoder (`hidden_size = 768`, `num_attention_heads = 8`, `head_dim = 96`, `intermediate_size = 2304`), 4-layer GQA Transformer decoder (`hidden_size = 1024`, `num_attention_heads = 8`, `num_key_value_heads = 4`, `head_dim = 128`, `intermediate_size = 3072`), and alignment heads at encoder layers `8` (80 ms CTC, 14,965 tokens) and `18` (10 ms dense dilated Conv1d + masked GroupNorm boundary head). Upstream Nano `model.safetensors` has `data_base % 16 == 8` (unaligned).
- **2.0 (2B, 4.00 GiB BF16):** 48-layer FastConformer encoder (`hidden_size = 1280`, `num_attention_heads = 8`, `head_dim = 160`, `intermediate_size = 3840`), 8-layer GQA Transformer decoder (`hidden_size = 1024`, `num_attention_heads = 8`, `num_key_value_heads = 4`, `head_dim = 128`, `intermediate_size = 3072`), and alignment heads at encoder layers `8` and `24`. Although upstream 2B `model.safetensors` has `data_base = 218624` (`data_base % 16 == 0`), preceding `aux_ctc` biases shift all encoder and decoder weight matrices to interior offsets `abs_off % 16 == 14` (`abs_off % 4 == 2`). Both repos also contain a sibling `fp8_scales.safetensors` file without `model.safetensors.index.json`.
- **Shared acoustic and prompt contract:** 16 kHz mono audio (channel arithmetic mean before resampling), FP32 128-bin log-Mel spectrogram (`n_fft = 512`, `win_length = 400`, `hop_length = 160`, `preemphasis = 0.97`, `dither = 1e-5`, STFT `pad_mode = "constant"`, symmetric FP32 Hann window `N - 1 = 399`, `LOG_ZERO_GUARD = 2^-24`, `features_lengths = audio_lengths // 160`, per-utterance `ddof = 1` Bessel z-normalization with `std + 1e-5`), 8x depthwise-separable Conv2d subsampling (10 ms to 80 ms frames), `rms_norm_eps = 2.44140625e-10` (`2^-32`, standard one-centered RMSNorm), `conv_kernel_size = 9`, `vocab_size = 16384` with tied embeddings, disjoint quiet-point chunking searching `[idx + 30s, idx + 35s]` in `1600`-sample (100 ms) RMS steps (`max_audio_clip_s = 35`, `overlap_chunk_second = 5`), `max_length = 512`, 14 supported languages (`ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh`), automatic language detection (`<|unklang|>`), and `verbatim` vs `clean` transcript modes.

Upstream model-card benchmarks (Open ASR Leaderboard v1.18.0, 4 December 2026, and [Cohere Transcribe 2.0 technical report](https://cohere.com/research/papers/cohere-transcribe-2-0-robust-speech-recognition-with-timestamps-2026-12-07)) establish strong accuracy and throughput across both sizes:

| Metric | Transcribe 2.0 (2B) | Transcribe 2.0 Nano (450M) | Transcribe (03-2026, 2B) |
| --- | ---: | ---: | ---: |
| Open ASR Leaderboard 9-set / 7-set English WER (%) | 4.97 / 4.39 | 5.77 / 5.22 | 6.72 / 6.26 |
| Far-field ASR Leaderboard / CHiME-6 WER (%) | 8.13 / 13.26 | 12.95 / 14.92 | 15.03 / 16.02 |
| Long-form (6 sets) / Accented English (EdAcc) WER (%) | 7.77 / 11.99 | 8.20 / 12.84 | 14.07 / 14.28 |
| FLEURS 14-language average WER/CER (%) | 2.99 (zh 6.84) | 4.51 (zh 8.83) | 5.33 (zh 10.68) |
| SwitchLingua code-switching WER (%) | 7.05 | 14.91 | 17.31 |
| HushBench non-speech output rate (%) | 0.00 | 0.61 | 48.71 |
| FA-Bench (20 ms) / Nyra (50 ms) alignment F1 (%) | 71.0 / 83.1 | 71.4 / 83.4 | n/a |
| vLLM 1xH100 long audio / with timestamps (RTFx) | 4,310 / 3,969 | 8,120 / 6,115 | 2,735 / n/a |

Known upstream limitations to preserve in documentation and tests:

- **Offline chunked execution only:** The models do not decode token-by-token over live audio streams. Long audio partitions into disjoint chunks at quiet points inside `[30s, 35s]`.
- **No free-form prompting or custom vocabularies:** Conditioning accepts only `language` and `transcript_mode`.
- **No speaker diarization:** Multi-speaker attribution requires an external diarizer.
- **Short-clip auto language detection:** On clips under 3–4 s, `language = None` degrades WER (+0.90 pp on 2B, +2.29 pp on Nano) and does not emit a language label.
- **Nano code-switching gap:** Nano has 2.1x higher WER than 2B on mixed-language speech (14.91% vs 7.05% on SwitchLingua).
- **Timestamp evaluation scope:** Official timing benchmarks cover English, French, and Dutch; Chinese and Japanese time token-by-token.

Architectural and research value for Genie on Apple Silicon:

1. **First audio and encoder-decoder architecture in Genie:** Validates FastConformer blocks (depthwise-separable Conv2d subsampling, BatchNorm-folded Depthwise Conv1d, bidirectional RoPE with QK-Norm and non-power-of-two `head_dim` 96/160), cached cross-attention decoding, and CTC/dense dilated-Conv1d + masked GroupNorm alignment on Metal 3 and Metal 4.
2. **Acoustic quantization study:** Measures how `4bit-dynamic`, `5bit-dynamic`, and `8bit-dynamic` affect WER/CER, silence hallucination, and 10 ms / 80 ms timestamp F1 relative to native BF16 on Apple M5 Max.
3. **Apple Silicon throughput ceiling:** Explores compute-bound encoder TensorOps execution paired with low-overhead, static cross-KV decoding and multi-chunk batching.
4. **On-device Apple workflows:** Enables private macOS dictation, meeting transcription with 10 ms audio citations, SRT/VTT subtitling, forced alignment, and local voice-agent ingress without cloud upload.

### Goals

1. **Exact shared `cohere_asr_v2` runtime for both Nano and 2.0:** Load native BF16 and Genie-quantized (`Q4G64`, `Q5G64`, `Q6G64`, `Q8G64`) checkpoints for both `cohere-transcribe-2.0-nano` and `cohere-transcribe-2.0`, validate per-tensor 16B alignment (handling both Nano `data_base % 16 == 8` and 2B interior `abs_off % 16 == 14`), ignore `fp8_scales.safetensors`, implement native SentencePiece + alignment tokenizers, and match upstream `transformers` BF16 greedy output and timestamps.
2. **Self-contained pure-Rust audio ingress (`crates/audio`):** Decode WAV, FLAC, MP3, M4A/AAC-LC, and OGG (Vorbis and Opus) in-binary with `#![forbid(unsafe_code)]`, enforce streaming PCM duration limits, resample to 16 kHz mono with group-delay compensation, extract exact FP32 128-bin log-Mel spectrograms matching `CohereAsrFeatureExtractor`, and split audio longer than 35 s into disjoint quiet-point chunks with exact timestamp offset accumulation.
3. **Standard audio HTTP API and CLI:** Add OpenAI-compatible `POST /v1/audio/transcriptions`, standalone encoder-only `POST /v1/audio/alignments` (with encoder early-exit after layer `8` or `18`/`24`), and `genie transcribe` CLI while keeping `genie serve`, `genie plan`, `GET /v1/models`, and dynamic sleep/wake (`attach`/`detach`) unified and existing text/vision/decision endpoints untouched.
4. **Quantization, validation, and Hub publication for both models:** Extend `tools/convert` for `cohere_asr_v2` (including 3D `[out, in, 1]` pointwise Conv1d squeezing, nested encoder/decoder layer counts, and `alignment_tokenizer/` packaging), convert and validate `4bit-dynamic`, `5bit-dynamic`, and `8bit-dynamic` for both Nano and 2.0 on Apple M5 Max, verify all variants against native BF16 locally, and upload verified checkpoints via `HF_TOKEN` into [`gpustack/genie`](https://huggingface.co/collections/gpustack/genie) (6 public repos).
5. **Official dataset evaluation and hardware-grounded optimization:** Extend `tools/bench` with pinned upstream ASR datasets (`tests/samples.json`, `hf-audio/esb-datasets-test-only-sorted`, `google/fleurs`, plus silence hallucination checks), verify zero quality collapse across BF16 / 8-bit / 5-bit / 4-bit, optimize verified Metal hotspots from `GENIE_TRACE_ATTRIBUTION` without magic constants, and back-propagate verified Metal findings to [genie-metal-kernels-overview](../.agents/skills/genie-metal-kernels-overview/SKILL.md).

### Non-Goals

- Adding live token-by-token streaming ASR or WebSocket VAD streaming in this increment.
- Implementing speaker diarization, custom vocabulary boosting, or free-form audio prompting.
- Supporting `audio` inputs on `/v1/chat/completions`, `/v1/messages`, `/v1/responses`, or `/v1/systemone`.
- Requiring an external `ffmpeg` binary at runtime.
- Implementing speech translation (`/v1/audio/translations`) or text-to-speech (`/v1/audio/speech`).
- Fine-tuning or retraining upstream weights beyond `tools/convert` quantization and BatchNorm folding at load time.
- Committing model weights, audio datasets, tokens, hostnames, or local reports into Git.

## Proposal

Bring up `cohere-transcribe-2.0-nano` and `cohere-transcribe-2.0` through the 8-phase [genie-model-bringup](../.agents/skills/genie-model-bringup/SKILL.md) workflow. Reuse Genie's model-agnostic linear dispatch, cross-attention ([cross_attn.rs](../crates/metal/src/nn/cross_attn.rs)), and quantization primitives in `crates/metal`, add generic Conformer, Conv2d, bidirectional attention (`head_dim ∈ {96, 128, 160}`), dense dilated Conv1d, and masked GroupNorm primitives without modifying tuned LLM/VLM paths in place, isolate audio preprocessing in `crates/audio` and model orchestration in `crates/models/cohere_asr_v2`, and expose standard audio APIs in `crates/server` and `crates/genie`.

Coordinate implementation under `/my-crew` using `agy` agents (`--model <model> --effort <effort>`):

- `gemini-4-carbon` (default `medium`, `high` for hard bottlenecks): top-level architecture, numerical/safety verification, core Metal algorithm design, and performance bottleneck direction.
- `gemini-4-neon` (`medium`/`high`, `xhigh` for deep fallbacks): core cross-file Rust engineering, complex refactors, deep bug fixes, and multi-task review.
- `gemini-4-helium` (`low`/`medium` for retrieval, `high` for coding/testing, `xhigh` when implementing `gemini-4-carbon` designs): parallel implementation, converter/benchmark tooling, documentation alignment, and integration tests.

Every agent performing codebase search, refactoring, or cross-file edits MUST prioritize Serena MCP symbol tools. Every Metal kernel change MUST apply [genie-metal-kernels-overview](../.agents/skills/genie-metal-kernels-overview/SKILL.md) and back-propagate new verified hardware findings into that skill.

### User Stories

#### Story 1
As an Apple Silicon Genie user, I want to run native BF16 or dynamically quantized `cohere-transcribe-2.0-nano` and `cohere-transcribe-2.0` locally with `verbatim`/`clean` modes, auto or explicit language selection, 10 ms / 80 ms word timestamps, and standalone forced alignment, so that I get accurate offline speech recognition and timing with full privacy.

#### Story 2
As an application or dictation-tool developer, I want Genie to serve OpenAI-compatible `POST /v1/audio/transcriptions` and encoder-only `POST /v1/audio/alignments` over HTTP multipart upload alongside `genie transcribe` CLI, so that existing OpenAI audio clients, subtitle workflows, and macOS dictation apps integrate without custom glue.

#### Story 3
As a model maintainer, I want `tools/convert` to quantize both Nano and 2.0 into `4bit-dynamic`, `5bit-dynamic`, and `8bit-dynamic`, validate each checkpoint with zero findings, and publish verified repositories into `gpustack/genie` via `HF_TOKEN` once local Apple M5 Max gates pass, so that Apple Silicon users can download ready-to-run quantized ASR checkpoints.

#### Story 4
As an evaluation and performance engineer, I want `tools/bench` to evaluate BF16, `8bit-dynamic`, `5bit-dynamic`, and `4bit-dynamic` on official upstream datasets (14-language `tests/samples.json`, Open ASR Leaderboard public sets, 14-language FLEURS, silence non-speech checks, and word-timestamp alignment) and profile RTFx, latency, concurrency, and Peak RSS on Apple M5 Max, so that every published variant has verified accuracy and maximum hardware throughput.

### Core Features & Acceptance Criteria

1. **Pure-Rust Audio Decoding, Resampling, Exact FP32 Log-Mel Extraction, and Disjoint 35 s Chunking (`crates/audio`)**
   - Create a `#![forbid(unsafe_code)]` workspace crate `crates/audio` that decodes WAV, FLAC, MP3, M4A/AAC-LC, and OGG (both Vorbis and Opus) into mono 16 kHz `f32` PCM without requiring an external `ffmpeg` binary.
   - Audit transitive decoder/resampler crates for pure-Rust `#![forbid(unsafe_code)]`, compute stereo-to-mono arithmetic mean before resampling, strip resampler filter group delay so word timestamps do not drift, and enforce a streaming decoded PCM duration/sample cap during packet decode to stop decompression bombs with HTTP `413`.
   - Implement FP32 `CohereAsrFeatureExtractor` matching `processor_config.json` and upstream `transformers`: preemphasis (`0.97`), configurable `dither` (`0.0` deterministic or `1e-5`), STFT with `pad_mode = "constant"` (zero-padding `256` samples each side, NOT `reflect`), FP32 symmetric Hann window (`N - 1 = 399`, `periodic = false`) and FP32 128-bin Mel filterbank (ignoring the checkpoint's BF16 `preprocessor.featurizer.*` tensors whose rounding differs by `1.94e-3`), `LOG_ZERO_GUARD = 2^-24`, `features_lengths = audio_lengths // 160`, and per-utterance Bessel z-normalization (`ddof = 1`, `std + 1e-5`).
   - Reject `< 2` valid Mel frames (`< 320` samples at 16 kHz, guarding `0 / 0 = NaN`), empty, corrupt, unsupported, or oversized audio files cleanly with typed `AudioError` variants mapped to HTTP `400` / `413` / `415`.
   - Implement disjoint quiet-point splitting (`max_audio_clip_s = 35`, `overlap_chunk_second = 5`): search `[idx + 30s, idx + 35s]` in `1600`-sample (100 ms) RMS steps for minimum energy, emit non-overlapping chunks (`sum(chunk_samples) == total_samples`), rejoin chunk text with `" "` (or `""` for `zh`/`ja` and CJK-script auto-lang), and shift chunk timestamps by `(chunk_samples // 160) * 0.01s`.
   - **Parity Gate:** Extracted FP32 log-Mel tensors match `transformers` `CohereAsrFeatureExtractor` at `dither = 0.0` with bit-exact Mel filterbank (`0.0`), `mean_abs_diff <= 2e-6` and `max_abs_diff <= 2e-4` on real speech (`<= 1e-3` on synthetic narrowband tones; bounded by PyTorch's own CPU FP32 vs FP64 `torch.stft` divergence of `5.91e-5..1.47e-4` on near-silent bins), and exact `0.0` via FP64 mean/variance accumulation on pure digital silence.

2. **Shared `cohere_asr_v2` Runtime (`crates/models/cohere_asr_v2`) & Generic Metal Primitives (`crates/metal`)**
   - Parse `config.json`, `generation_config.json`, and `processor_config.json` (tolerating `model_max_length ~ 10^30 > u64::MAX` in `tokenizer_config.json`) for both Nano (`24L/768/hd96`, `4L/1024`, boundary layer `18`) and 2.0 (`48L/1280/hd160`, `8L/1024`, boundary layer `24`).
   - Implement `#![forbid(unsafe_code)]` SentencePiece `Precompiled` Darts-clone trie + `ByteFallback` (`<0x00>`..`<0xFF>`) BPE decoding/encoding for `tokenizer.json` and `alignment_tokenizer/tokenizer.json` (sparse IDs `14,716` / blank `14,964`, regex normalizer including Oniguruma-equivalent character-class intersection and lookaround, plus full Unicode NFKC + `.casefold()` where `"ß" -> "ss"`). Construct the 6-token decoder prompt directly as `[13764, startofcontext, startoftranscript, pnc, mode_id, lang_id]` to avoid double `"▁"` prepending.
   - Support mixed-precision loading across `BF16`, `Q4G64`, `Q5G64`, `Q6G64`, and `Q8G64`. Prefer `model.safetensors` when `model.safetensors.index.json` is absent (ignoring `fp8_scales.safetensors`). Validate `(data_base + rel_start) % 16 == 0` across **every** GPU weight tensor before taking zero-copy `mmap`, falling back cleanly to aligned memory upload with `genie: warning:` and zero double-residency for both Nano (`data_base % 16 == 8`) and 2B (`data_base % 16 == 0` with interior `abs_off % 16 == 14`).
   - Accept both 3D BF16 `[out, in, 1]` and 2D quantized `[out, packed]` `pointwise_conv{1,2}.weight` (supporting coexisting 1D additive `.bias` and 2D affine `.biases`), fold `encoder.layers.<L>.conv.batch_norm` statically into `depthwise_conv` weight and bias at load time, keep standard one-centered RMSNorm (`eps = 2.44140625e-10`) without `(1 + w)` detectors, and keep tied `token_embedding.weight` (`[16384, 1024]`) row-major gatherable.
   - Implement FastConformer encoder with explicit padded-frame zeroing before `conv.0`, after every depthwise-separable `Conv2d` subsampling stage (`conv.0/2/3/5/6`), and before every Conformer `depthwise_conv` (`k = 9, pad = 4`) so batched utterances never bleed across padding. Support encoder early-exit at layer `8` (`80ms`) or `18`/`24` (`10ms`) during standalone forced alignment.
   - Implement `encoder_bridge` and GQA Transformer decoder (`8:4` causal self-attention with per-head QK-RMSNorm + NeoX `rotate_half` RoPE, `8:8` cross-attention with QK-Norm, no RoPE, and once-per-chunk cached encoder K/V projections reusing `nn_cross_attn`, SwiGLU FFN, tied `16384` embedding/`lm_head`, decoding up to `max_length = 512`).
   - Implement both alignment heads and Viterbi/DP word aligner: `aux_ctc.heads.8.net.1` (`[14965, D, 1]` 80 ms CTC head) and `aux_ctc.boundary_head` (dense `[256, 128, 5]` `mel_proj` + 4 dense dilated Conv1d `[256, 256, 5]` blocks `dilations = [1, 2, 4, 8]` + utterance-wide masked `GroupNorm(num_groups = 1, num_channels = 256, eps = 1e-5)` over `(C, T_valid)`), including fast-speech `split = 2` CTC doubling, 80 ms fallback reporting `alignment_error`, CJK token timing, and zero-word silence handling. Skip `aux_ctc` when timestamps are not requested, and skip the decoder during forced alignment.
   - Keep `crates/metal` strictly model-agnostic (no `cohere*` names, no `_m1`–`_m15` row suffixes, never routing `width = 96/160` through `nn_core.metal`'s `width % 64` no-op, isolating Metal 4 `mpp::tensor_ops` in `*_tensor.metal` + `*_tensor.tensor`, registering every new kernel in [metallib.rs](../crates/metal/src/metallib.rs), [attribution.rs](../crates/metal/src/attribution.rs), and `tools/verify`).
   - **Oracle Parity Gate (before any fusion/optimization):** Against `transformers>=5.27.0` (`CohereAsrV2ForConditionalGeneration` BF16) on all 28 official `tests/audio/*.wav` clips across all 14 languages (`verbatim` and `clean`, explicit and auto language) for both Nano and 2.0: `100.0%` greedy token agreement on deterministic `dither = 0.0` reference (matching live `transformers` with `dither = 0.0` and `samples.json["nemo_transcript"]`), zero NaN, and 10 ms / 80 ms word timestamp agreement within `<= 20 ms` / `<= 80 ms` against `tests/samples.json`.

3. **Engine Scheduling, HTTP Audio API, and CLI (`crates/engine`, `crates/server`, `crates/genie`)**
   - Add `ModelKind::Transcription` (`"transcription"`, capabilities `&["audio_transcriptions", "audio_alignments"]`), `pub trait AudioEngine: Send + Sync`, and `ModelRuntime::Transcription(Arc<dyn AudioEngine>)` in [crates/server/src/engine.rs](../crates/server/src/engine.rs), enforcing pre-wake HTTP `400` kind-mismatch guards across all 6 cross-endpoint pairs without waking sleeping models.
   - Implement `AsrEngine` in `crates/engine/src/asr_resident.rs` with multi-chunk encoder batching, concurrent request batching, `CancelToken` checks between audio chunks and every decoder step, `ModelTopology::EncoderDecoder` in [startup_log.rs](../crates/engine/src/startup_log.rs), exact ASR UMA accounting in `planner.rs` (`prefix_cache_budget = 0`, `lookup_window = 0`, ignoring `fp8_scales.safetensors`), `genie generate` refusal hinting `genie transcribe`, and full `registry.rs` sleep/wake (`attach`/`detach`) integration.
   - Enable `axum` `multipart` feature in [crates/server/Cargo.toml](../crates/server/Cargo.toml) and wire configurable audio body limit (`DEFAULT_AUDIO_MAX_BODY_BYTES = 100 MiB`, `--max-audio-bytes` / `GENIE_MAX_AUDIO_BYTES`) into both route-level `DefaultBodyLimit` and the outer `PAYLOAD_TOO_LARGE` middleware in [api.rs](../crates/server/src/api.rs) + `MultipartError::status()`. Support field-order-independent multipart parsing (including `file` before `model`) with bounded text-field caps before model wake.
   - **`POST /v1/audio/transcriptions`** (`multipart/form-data`):
     - OpenAI-standard fields: `file` (required), `model` (required), `language` (optional, case-insensitive 14 ISO-639-1 codes, or `""`/`"auto"`/omitted for `<|unklang|>`), `response_format` (`json` default, `text`, `verbose_json`, `srt`, `vtt`), `timestamp_granularities[]` (also accepting `timestamp_granularities`, values `word` / `segment`, requiring `response_format = verbose_json` or returning HTTP `400`), and `temperature` (`0.0` default; reject `< 0` / `> 1` / `NaN` with `400`).
     - Optional Cohere/Genie extension fields (direct multipart form fields or OpenAI SDK `extra_body` flattened fields): `transcript_mode` (`verbatim` default, `clean`) and `timestamp_resolution` (`10ms` default, `80ms`).
     - Accept empty/whitespace `prompt = ""` as a no-op; reject non-empty `prompt`, `stream = true`, unsupported `language`, invalid `transcript_mode`, invalid `response_format`, or missing `file` with explicit HTTP `400` JSON errors.
     - Emit exact `Content-Type` and formats: `application/json` for `json` (`{"text": "..."}`) and `verbose_json` (`task`, `language` using `"unknown"` string when auto-detected, `duration`, `text`, `words`, `segments`), `text/plain; charset=utf-8` for `text` and `srt` (1-based cues, `,` ms separator), and `text/vtt; charset=utf-8` for `vtt` (`WEBVTT\n\n`, `.` ms separator).
   - **`POST /v1/audio/alignments`** (`multipart/form-data`):
     - Fields: `file` (required), `model` (required), `text` (required transcript to align), `language` (optional), `timestamp_resolution` (`10ms` default, `80ms`).
     - Run encoder (early-exiting at layer `8` or `18`/`24`) + alignment heads only and return JSON with `words` (`word`, `start`, `end`), `unaligned_words`, `alignment_error` (`Option<String>`), and `duration`.
   - Add `genie transcribe` CLI subcommand in [main.rs](../crates/genie/src/main.rs) supporting `--model`, `<audio-path>`, `--language`, `--transcript-mode`, `--response-format`, `--timestamps` (`none` | `word` | `segment`), `--timestamp-resolution` (`10ms` | `80ms`), and `--align <text>`.
   - Keep all existing routes (`/v1/models`, `/v1/chat/completions`, `/v1/messages`, `/v1/responses`, `/v1/systemone`) and shipped models 100% backward compatible.

4. **Converter Support, M5 Max Quantization, and Hub Release (`tools/convert`)**
   - Generalize `drive.py` layer-count discovery for nested `encoder_config`/`decoder_config` and create parent directories in `copy_runtime_files` (`alignment_tokenizer/*`).
   - Add a `cohere_asr_v2` model adapter (`tools/convert/convert/models/cohere_asr_v2.py`) and `manifest_cohere_asr_v2.toml` supporting `q4-dynamic`, `q5-dynamic`, and `q8-dynamic` presets plus `--preserve-sensitive` overrides.
   - Squeeze 3D `[out, in, 1]` `pointwise_conv{1,2}.weight` to 2D via `VirtualTensorSpec` for affine group-64 quantization (handling `.bias` + `.biases` coexistence) while preserving acoustic/sensitive tensors in BF16 by default: `preprocessor.featurizer.*`, `encoder.pre_encode.*`, `conv.depthwise_conv.*`, `conv.batch_norm.*`, all `*norm*`, `aux_ctc.*` alignment heads, and tied `token_embedding` / `encoder_bridge` in BF16/sensitive tier.
   - Package all runtime files (`config.json`, `generation_config.json`, `processor_config.json`, `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `chat_template.jinja`, `alignment_tokenizer/tokenizer.json`, `alignment_tokenizer/tokenizer_config.json`), extend [validate.py](../tools/convert/convert/validate.py) (`_check_runtime_files` + weight/shape validation, `0` findings), and update [upload.py](../tools/convert/convert/upload.py) ASR model cards (`base_model`, `base_model_relation: quantized`, Apache-2.0, zero host paths).
   - Convert and validate all 6 checkpoints on local Apple M5 Max:
     - `gpustack/Cohere-Transcribe-2.0-Nano-MLX-4bit-dynamic`
     - `gpustack/Cohere-Transcribe-2.0-Nano-MLX-5bit-dynamic`
     - `gpustack/Cohere-Transcribe-2.0-Nano-MLX-8bit-dynamic`
     - `gpustack/Cohere-Transcribe-2.0-MLX-4bit-dynamic`
     - `gpustack/Cohere-Transcribe-2.0-MLX-5bit-dynamic`
     - `gpustack/Cohere-Transcribe-2.0-MLX-8bit-dynamic`
   - After all local M5 Max accuracy, anti-collapse, and performance gates pass (applying `--preserve-sensitive` fixes first if any variant drifts), upload all 6 checkpoints as public repositories via `HF_TOKEN` and add them to [`gpustack/genie`](https://huggingface.co/collections/gpustack/genie).

5. **Official Benchmark Suites, M5 Max Full-Precision Matrix, and Metal Optimization (`tools/bench` + `crates/metal`)**
   - Register `cohere-transcribe-2.0-nano` and `cohere-transcribe-2.0` (`is_asr_model = True`) in [config.py](../tools/bench/bench/config.py) and add ASR suites in `tools/bench` using pinned, public, ungated upstream datasets:
     - **`asr-samples`:** Official repository `tests/audio/*.wav` + `tests/samples.json` (28 clips across all 14 languages) scoring WER/CER plus 10 ms and 80 ms word-timestamp agreement (20 ms / 50 ms F1 and mean/max boundary error).
     - **`open-asr`:** Public Open ASR Leaderboard subsets (`ami`, `earnings22`, `gigaspeech`, `spgispeech`, `urgent2024`, `voxpopuli`) pinned to [`hf-audio/esb-datasets-test-only-sorted`](https://huggingface.co/datasets/hf-audio/esb-datasets-test-only-sorted) commit `de79e57adf9983993bcc72586d7313460825f5eb`, using streaming/row-group Parquet iteration stratified across shards (avoiding 348 MB full-file OOM and duration-descending shard-0 bias) with standard Open ASR text normalization.
     - **`fleurs`:** Multilingual 14-language subset pinned to [`google/fleurs`](https://huggingface.co/datasets/google/fleurs) commit `70bb2e84b976b7e960aa89f1c648e09c59f894dd` with an explicit 14-language locale-to-ISO table (`cmn_hans_cn <-> zh`, `ar_eg <-> ar`, `es_419 <-> es`, `pt_br <-> pt`, `en_us <-> en`, etc.), scoring WER (CER for `zh`, `ja`, `ko`).
     - **`asr-silence`:** Deterministic digital-silence and low-level noise clips verifying non-speech hallucination rate (`<= 1.0%` non-empty output).
     - **`asr-perf`:** Short-form (5–15 s) and long-form (> 60 s) latency, RTFx (transcription only, with 10 ms / 80 ms word timestamps, and encoder-only forced alignment), concurrent throughput (`c = 1, 4, 8`), and Peak RSS.
   - **M5 Max Anti-Collapse Gate (paired-item comparison against native BF16 on the same host):**
     - `8bit-dynamic`: WER/CER delta `<= +0.15 pp`, timestamp F1 drop `<= 0.5 pp`, silence hallucination `<= 1.0%`.
     - `5bit-dynamic`: WER/CER delta `<= +0.35 pp`, timestamp F1 drop `<= 1.0 pp`, silence hallucination `<= 1.0%`.
     - `4bit-dynamic`: WER/CER delta `<= +0.75 pp`, timestamp F1 drop `<= 1.5 pp`, silence hallucination `<= 1.0%`.
     - If any preset exceeds its tolerance, run `--preserve-sensitive` A/B sweeps until quality recovers before uploading.
   - **Attribution-Guided Performance Maximization & Living KB Back-Propagation:**
     - Profile `GENIE_TRACE_ATTRIBUTION=kernel:<path>` on Apple M5 Max across BF16 and quantized variants for single-stream short/long audio and concurrent batches.
     - Optimize verified bottlenecks from physical root causes (Metal 4 TensorOps for encoder projections, shared input quantization across QKV and SwiGLU siblings, `head_dim = 96 / 160` Metal 4 `matmul2d` / Metal 3 tiled bidirectional attention, fused Conformer Conv module, static cross-KV caching, single-encoder decode loop without per-step sync, and batched multi-chunk encoding).
     - Register all new kernels in [attribution.rs](../crates/metal/src/attribution.rs) and `tools/verify` (`make verify && make verify negative-control && make verify roofline && make verify roofline-negative-control`), report clean un-instrumented RTFx and latency, and back-propagate verified Metal findings to [genie-metal-kernels-overview](../.agents/skills/genie-metal-kernels-overview/SKILL.md).

6. **Documentation Alignment**
   - Update [docs/serve.md](../docs/serve.md), [docs/convert.md](../docs/convert.md), [docs/bench.md](../docs/bench.md), [tools/convert/README.md](../tools/convert/README.md), and [tools/bench/README.md](../tools/bench/README.md) in the same change to document `cohere_asr_v2`, `/v1/audio/transcriptions`, `/v1/audio/alignments`, `genie transcribe`, `--max-audio-bytes`, quantization presets, and pinned ASR benchmark suites.

### Notes / Constraints / Caveats

- **Build & verification environment:** All builds, unit/integration/device tests, `make verify` runs, `tools/convert` quantizations, `tools/bench` evaluations, and Hugging Face Hub uploads execute on the local **Apple M5 Max** host (64 GiB UMA, 40-core GPU, Metal 4). Python `transformers>=5.27.0` oracle checks run in an ephemeral local `uv` environment outside the Git tree.
- **Single-binary invariant:** Genie ships as one self-contained macOS Rust binary. Audio decoding and resampling in `crates/audio` must use audited pure-Rust `#![forbid(unsafe_code)]` crates with no runtime dependency on external `ffmpeg` or `sox`.
- **Workspace safety invariant:** Enforce `#![forbid(unsafe_code)]` across `crates/audio`, `crates/models/cohere_asr_v2` (except an optional minimal vetted `mmap` module if zero-copy loading is used), `crates/engine`, `crates/server`, and `crates/genie`.
- **Exact numeric & norm constants:** Read `rms_norm_eps = 2.44140625e-10` from `config.json`. All `cohere_asr_v2` RMSNorm layers are standard one-centered `w * x * rsqrt(var + eps)`; never pass them to `blocks::norm_weight_centering_warning` (whose `0.25` threshold false-positives on trained `norm_self_att` / `norm_feed_forward1` means near `0.12–0.15`).
- **Per-tensor alignment hazard:** Both Nano (`data_base % 16 == 8`) and 2B (`data_base % 16 == 0` with interior weights at `abs_off % 16 == 14`) have unaligned GPU weight offsets. Validate every GPU tensor offset before retaining a zero-copy `mmap`, and ignore `fp8_scales.safetensors` during shard discovery.
- **Zero-regression blast radius:** Do not modify tuned LLM/VLM Metal kernels or dispatch cutoffs in place for `head_dim = 96 / 160` or Conformer shapes; add shape- or tier-gated kernels and verify existing suites.
- **No magic-constant tuning:** Every tiling, batching, or dispatch cutoff must trace to hardware geometry (tile size, GPU core count, UMA headroom, or exact frame/chunk capacity).

### Boundaries

- **Always:**
  - Verify `100.0%` greedy token parity against the official `transformers` BF16 oracle (`dither = 0.0`) before fusing or optimizing Metal kernels.
  - Keep `crates/metal` model-agnostic and register every new kernel in `metallib.rs`, `attribution.rs`, and `tools/verify` (+ negative control).
  - Run `tools/convert validate` (`0` findings) and M5 Max anti-collapse evaluation against BF16 before uploading to Hugging Face Hub.
  - Prioritize Serena MCP symbol tools for code navigation and cross-file edits across `/my-crew` agents.
  - Back-propagate newly verified Apple Silicon Metal kernel knowledge into `.agents/skills/genie-metal-kernels-overview/`.
- **Ask first:**
  - Any breaking change to existing HTTP endpoints (`/v1/chat/completions`, `/v1/messages`, `/v1/responses`, `/v1/systemone`) or CLI flags.
  - Relaxing an anti-collapse WER/CER or timestamp F1 tolerance if a `4bit-dynamic` checkpoint cannot meet target accuracy even after `--preserve-sensitive` sweeps.
  - Adding a non-pure-Rust or C-linked system library dependency for audio decoding.
- **Never:**
  - Commit model weights, audio datasets or real speech recordings, benchmark caches, `HF_TOKEN`, hostnames, IP addresses, or local report paths into Git.
  - Put model brand names (`cohere*`) or `_m1`–`_m15` row suffixes into `crates/metal` kernel identifiers.
  - Mutate tuned existing Metal kernels in place without regression verification on shipped LLM/VLM shapes.
  - Upload unverified or failing quantized checkpoints to public Hugging Face repositories or `gpustack/genie`.

### Risks and Mitigations

- **Missing in-tree SentencePiece `Precompiled` Darts-trie, `ByteFallback`, and `alignment_tokenizer` regex/casefold support** → Implement and parity-test both tokenizers against `transformers` `AutoProcessor` across all 14 languages (including German `"ß"` casefold, Arabic `\u{066B}` decimal regex, sparse ID `14,964`, and `[13764, ...]` 6-token prompt IDs) before wiring full model decoding.
- **Interior weight misalignment on 2B (`data_base % 16 == 0`, `abs_off % 16 == 14`) and header misalignment on Nano (`data_base % 16 == 8`)** → Validate `(data_base + rel_start) % 16 == 0` across every GPU weight tensor before zero-copy `mmap`, fall back to aligned `F_NOCACHE` upload without double-residency, and gate with synthetic tests for both misalignment modes.
- **Audio/STFT/chunking drift (`constant` vs `reflect` padding, FP32 vs BF16 Hann/Mel, `ddof = 1` short-clip `0/0` NaN, disjoint `[30s, 35s]` split, OGG/Opus, decompression bombs)** → Match upstream FP32 `CohereAsrFeatureExtractor` formulas verbatim (`max_abs_diff <= 1e-5` at `dither = 0.0`), support WAV/FLAC/MP3/M4A/OGG-Vorbis/OGG-Opus with streaming duration caps, and reject `< 2` frames cleanly.
- **`aux_ctc.boundary_head` misimplemented as depthwise causal Conv1d or per-frame LayerNorm** → Implement dense `[256, C_in, 5]` symmetric dilated Conv1d (`[1, 2, 4, 8]`) and utterance-wide masked `GroupNorm(1, 256)` over `(C, T_valid)` verified against FP64 CPU reference + `--negative-control` in `tools/verify`.
- **Padded-batch convolution bleed across unequal utterance lengths and silent `width % 64` no-op in `rmsnorm_to_f16_rowsums_impl`** → Zero padded frames before `conv.0`, after each Conv2d stage, and before every Conformer `depthwise_conv`; use dedicated per-head QK-RMSNorm (`96/128/160`) + NeoX RoPE; gate with a `[4s, 34s]` batched vs single-item invariance test.
- **3D `[out, in, 1]` `pointwise_conv{1,2}.weight`, nested `encoder_config`/`decoder_config` layer counts, and `alignment_tokenizer/` subdirectory crash `tools/convert`** → Squeeze 3D pointwise weights to 2D via `VirtualTensorSpec` (Rust loader accepting both 3D BF16 and 2D quantized alongside 1D `.bias` + 2D `.biases`), generalize `drive.py` layer discovery and parent-dir creation, and verify `0` findings in `validate.py`.
- **Oversized audio uploads hit `crates/server`'s `1 MiB` outer middleware or `file`-before-`model` multipart ordering** → Add `DEFAULT_AUDIO_MAX_BODY_BYTES = 100 MiB` wired into both route-level `DefaultBodyLimit` and outer `PAYLOAD_TOO_LARGE` middleware + `MultipartError::status()`, and parse bounded multipart fields before calling `acquire_model_async`.
- **Aggressive 4-bit quantization degrades acoustic WER/CER, silence rejection, or 10 ms timestamps** → Preserve acoustic frontends (`pre_encode`, `depthwise_conv`, `batch_norm`, `*norm*`), `aux_ctc` alignment heads, and tied `token_embedding` in BF16/sensitive tier by default, verify every variant against native BF16 on M5 Max, and apply `--preserve-sensitive` sweeps if any metric crosses tolerance.

## Design Details

### Commands

**Execution environment:** Local **Apple M5 Max** (64 GiB UMA, 40-core GPU, Metal 4).

```sh
# Build Metal kernel libraries (Metal 3 + Metal 4) and release binary
make build metallib
make build

# Format, clippy, metallib freshness, and KEP spec validation
make lint
make lint specs

# Workspace unit, CPU-only, integration, and focused crate tests
make test
make test cpu
cargo test -p audio -p cohere_asr_v2 -p engine -p server -p genie

# Shipped Metal kernel correctness, Roofline, and negative-control verification
make verify
make verify negative-control
make verify roofline
make verify roofline-negative-control

# Ephemeral Python oracle verification (outside Git tree via uv)
uv run --python 3.11 --with "transformers[torch,audio]>=5.27.0" python3 -c "import transformers; print(transformers.__version__)"

# Converter unit tests, conversion, validation, and Hub upload (via HF_TOKEN)
make test convert
python3 tools/convert/cli.py convert --model <src-dir> --preset <q4-dynamic|q5-dynamic|q8-dynamic> --source-repo <CohereLabs/cohere-transcribe-2.0[-nano]> --out <out-dir>
python3 tools/convert/cli.py validate <out-dir>
python3 tools/convert/cli.py upload <out-dir> --repo gpustack/<repo-name> --collection gpustack/genie

# Benchmark harness unit tests and M5 Max ASR evaluation
make test harness
python3 tools/bench/run.py --models cohere-transcribe-2.0-nano,cohere-transcribe-2.0 --engines genie --suites asr-samples,open-asr,fleurs,asr-silence,asr-perf

# Local CLI transcription, forced alignment, planning, and HTTP serving
./target/release/genie plan <model-dir>
./target/release/genie transcribe --model <model-dir> sample.wav --timestamps word
./target/release/genie transcribe --model <model-dir> sample.wav --align "reference transcript"
./target/release/genie serve --model <model-dir>
```

### Project Structure

```text
crates/
├── audio/                                 # New pure-Rust audio decode (WAV/FLAC/MP3/M4A/OGG Vorbis+Opus), 16 kHz resample, FP32 log-Mel, & disjoint 35 s chunker
├── metal/
│   ├── kernels/                           # Generic Conv2d subsampling, Conformer conv/bias-SwiGLU, QK-Norm+RoPE, bidirectional attn (hd 96/128/160), dense dilated Conv1d, & masked GroupNorm
│   └── src/{metallib.rs,attribution.rs,nn.rs,nn/conformer.rs}  # Model-agnostic dispatch wrappers & attribution registration
├── models/
│   └── cohere_asr_v2/                     # New shared crate for cohere-transcribe-2.0-nano (450M) & cohere-transcribe-2.0 (2B)
│       ├── src/{config.rs,tokenizer.rs,weights.rs,encoder.rs,decoder.rs,alignment.rs,model.rs}
│       └── tests/                         # Tokenizer, unaligned-shard (Nano + 2B), parity, mask-bleed, timestamp, & forced-alignment tests
├── engine/
│   └── src/{asr_resident.rs,startup_log.rs,lib.rs}  # ASR resident scheduler, multi-chunk/request batching, & cancellation
├── server/
│   ├── Cargo.toml                         # Enable axum multipart feature
│   └── src/{api.rs,audio.rs,engine.rs,lib.rs}  # ModelKind::Transcription, AudioEngine, POST /v1/audio/{transcriptions,alignments}, & audio body-limit middleware
└── genie/
    └── src/{main.rs,adapter.rs,planner.rs,registry.rs}  # `genie transcribe` CLI, cohere_asr_v2 detection, ASR UMA `genie plan`, & sleep/wake
tools/
├── verify/                                # Deterministic GPU verification & negative controls for new Metal kernels
├── convert/
│   ├── manifest_cohere_asr_v2.toml        # Mixed-precision presets (q4/q5/q8-dynamic) & --preserve-sensitive rules
│   └── convert/{drive.py,validate.py,upload.py,models/cohere_asr_v2.py}  # 3D->2D pointwise Conv1d quant, nested layer discovery, & alignment_tokenizer packaging
└── bench/bench/
    ├── config.py                          # Register cohere-transcribe-2.0-nano & cohere-transcribe-2.0
    ├── eval_suite.py                      # Pinned ESB Open ASR & 14-language FLEURS manifests
    └── asr_eval.py                        # Streaming Parquet reader, WER/CER, 10ms/80ms timestamp F1, silence guard, & RTFx runner
docs/                                      # Updated serve.md, convert.md, and bench.md
.agents/skills/genie-metal-kernels-overview/  # Living Metal KB updates from Apple Silicon profiling
```

### Code Style

Follow [AGENTS.md](../AGENTS.md) Rust and Metal conventions (`UpperCamelCase` acronyms such as `Bf16`, `Asr`, `Ctc`, `Gqa`, `Kv`, `F32`, `Result`-based error handling, `#![forbid(unsafe_code)]` outside vetted Metal/mmap boundaries, compiler-derived `#[repr(C)]` constant-buffer layouts, and model-agnostic `crates/metal` kernel names without `_m1`–`_m15` row suffixes). Keep server model-kind routing explicit as in [engine.rs](../crates/server/src/engine.rs):

```rust
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelKind {
    #[default]
    Generation,
    Decision,
    Transcription,
}
```

### Implementation Plan

> All coordinated workers executing tasks below under `/my-crew` (`agy --model <model> --effort <effort>`) MUST prioritize Serena MCP symbol tools for repository navigation, symbol lookup, and cross-file edits. All Metal kernel changes MUST follow [genie-metal-kernels-overview](../.agents/skills/genie-metal-kernels-overview/SKILL.md) and back-propagate verified findings into that skill.

- [x] **T1 · Pure-Rust audio ingress, exact FP32 log-Mel & disjoint 35 s quiet-point chunker (`crates/audio`, PoC-verified)**
      Blocked by: None
      Owns: `Cargo.toml` (adding `crates/audio`), `crates/audio/**`
      Agent: `gemini-4-neon` (`high`)
      Gate: review
      Acceptance: Add `#![forbid(unsafe_code)]` workspace crate `crates/audio` using audited pure-Rust dependencies (no `ffmpeg`) decoding WAV (PCM16/24/F32), FLAC, MP3, M4A/AAC-LC, OGG/Vorbis, and OGG/Opus; downmix stereo via channel arithmetic mean before group-delay-compensated 16 kHz resampling; enforce streaming decoded PCM duration/sample cap against decompression bombs; implement exact FP32 `CohereAsrFeatureExtractor` (`preemphasis = 0.97`, configurable `dither`, STFT `pad_mode = "constant"`, FP32 symmetric Hann `N - 1 = 399`, FP32 128-bin Mel filterbank, `LOG_ZERO_GUARD = 2^-24`, `features_lengths = L // 160`, `ddof = 1` Bessel z-norm, rejecting `< 2` frames cleanly); implement disjoint `[idx + 30s, idx + 35s]` 100 ms RMS quiet-point chunker (`sum(chunk_samples) == total_samples`), `" "` vs `""` (`zh`/`ja`/CJK auto) text join, and `(chunk_samples // 160) * 0.01s` timestamp offsets; verify bit-exact Mel filterbank (`0.0`), real-speech `mean_abs_diff <= 2e-6` / `max_abs_diff <= 2e-4` (`<= 1e-3` narrowband tones), and exact `0.0` silence at `dither = 0.0` against `transformers` `CohereAsrFeatureExtractor`.
      Verify: `cargo test -p audio`

- [x] **T2 · Model-agnostic Conformer, Conv2d, QK-Norm/RoPE, bidirectional attention (`head_dim ∈ {96, 128, 160}`), dense dilated Conv1d & masked GroupNorm Metal primitives (`crates/metal` + `tools/verify`)**
      Blocked by: None
      Owns: `crates/metal/kernels/nn_conformer*`, `crates/metal/kernels/nn_conv2d*`, `crates/metal/kernels/nn_bidir_attn*`, `crates/metal/src/nn/conformer.rs`, `crates/metal/src/nn.rs`, `crates/metal/src/metallib.rs`, `crates/metal/src/attribution.rs`, `tools/verify/**`
      Agent: `gemini-4-carbon` (`medium`, kernel architecture) + `gemini-4-helium` (`xhigh`, implementation & verify suites)
      Gate: review
      Acceptance: Add strictly model-agnostic Metal 3 (and Metal 4 `*_tensor.metal` + `*_tensor.tensor`) primitives without mutating tuned LLM/VLM kernels: mask-zeroing depthwise-separable Conv2d subsampling (`k = 3, s = 2` + `1x1` + SiLU), additive-bias SwiGLU, Conformer Conv module (bias + GLU + valid-frame mask zeroing + symmetric depthwise Conv1d `k = 9, pad = 4` + SiLU), per-head QK-RMSNorm (`width ∈ {96, 128, 160}`, `eps = 2^-32`, never routing through `nn_core.metal`'s `width % 64` no-op) + NeoX `rotate_half` RoPE, mask-aware/ragged bidirectional multi-head attention covering `head_dim ∈ {96, 128, 160}` (Metal 4 `matmul2d` where `96 = 6x16` / `160 = 10x16` + Metal 3 fallback), and dense dilated Conv1d (`[256, C_in, 5]`, `dilation ∈ {1, 2, 4, 8}`) + utterance-wide masked `GroupNorm(1, 256, eps = 1e-5)` over `(C, T_valid)`. Register all kernels in `metallib.rs`, `attribution.rs`, and `tools/verify` with FP64 CPU reference checks and `--negative-control` rejection.
      Verify: `make build metallib && cargo test -p metal && make verify && make verify negative-control`

- [x] **T3 · `crates/server` audio endpoints (`POST /v1/audio/transcriptions`, `POST /v1/audio/alignments`) & `ModelKind::Transcription` / `AudioEngine` seam**
      Blocked by: None
      Owns: `crates/server/Cargo.toml`, `crates/server/src/**`, `crates/server/tests/**`
      Agent: `gemini-4-helium` (`high`)
      Gate: review
      Acceptance: Enable `axum` `multipart`; add `ModelKind::Transcription` (`"transcription"`, capabilities `&["audio_transcriptions", "audio_alignments"]`), `AudioEngine` trait (`transcribe`, `align`), and `ModelRuntime::Transcription(Arc<dyn AudioEngine>)` with pre-wake HTTP `400` mismatch checks across all 6 cross-endpoint pairs; wire configurable `DEFAULT_AUDIO_MAX_BODY_BYTES = 100 MiB` into route `DefaultBodyLimit`, outer `PAYLOAD_TOO_LARGE` middleware in `api.rs`, and `MultipartError::status()`; implement field-order-independent multipart parsing (`file` before `model`) with bounded text-field limits; enforce OpenAI/Cohere contracts (`timestamp_granularities[]` and `timestamp_granularities`, requiring `verbose_json` or `400`; empty `prompt = ""` no-op vs non-empty `prompt` / `stream = true` -> `400`; `transcript_mode`; `timestamp_resolution`; `"language": "unknown"` for auto-detect `verbose_json`; exact `Content-Type` for `json`/`verbose_json`/`text`/`srt` `,`/`vtt` `.`; `alignment_error` on `/v1/audio/alignments`); add unit and fake-engine integration tests.
      Verify: `cargo test -p server`

- [x] **T4 · `tools/convert` `cohere_asr_v2` adapter, 3D pointwise Conv1d quantization, validation & card packaging (PoC-verified)**
      Blocked by: None
      Owns: `tools/convert/**`
      Agent: `gemini-4-helium` (`high`)
      Gate: review
      Acceptance: Generalize `drive.py` layer-count discovery for nested `encoder_config`/`decoder_config` and create parent directories in `copy_runtime_files` (`alignment_tokenizer/*`); add `tools/convert/convert/models/cohere_asr_v2.py` and `manifest_cohere_asr_v2.toml` (`q4-dynamic`, `q5-dynamic`, `q8-dynamic` + `--preserve-sensitive`); squeeze 3D `[out, in, 1]` `pointwise_conv{1,2}.weight` to 2D via `VirtualTensorSpec` for affine group-64 quantization (handling `.bias` + `.biases` coexistence) while keeping `preprocessor.featurizer.*`, `pre_encode.*`, `depthwise_conv.*`, `batch_norm.*`, `*norm*`, `aux_ctc.*`, and tied `token_embedding` in BF16/sensitive tier; enable `cohere_asr_v2` runtime/weight validation in `validate.py` (`0` findings); update `upload.py` ASR model card generation; add positive and negative unit tests.
      Verify: `make test convert`

- [x] **T5 · `tools/bench` pinned official ASR evaluation & performance suites (`asr-samples`, `open-asr`, `fleurs`, `asr-silence`, `asr-perf`)**
      Blocked by: None
      Owns: `tools/bench/**`
      Agent: `gemini-4-helium` (`high`)
      Acceptance: Register `cohere-transcribe-2.0-nano` and `cohere-transcribe-2.0` (`is_asr_model = True`) in `config.py`; add pinned manifests for `hf-audio/esb-datasets-test-only-sorted` (`de79e57adf9983993bcc72586d7313460825f5eb`) and `google/fleurs` (`70bb2e84b976b7e960aa89f1c648e09c59f894dd`) with explicit 14-language locale-to-ISO mapping (`cmn_hans_cn <-> zh`, `ar_eg <-> ar`, `es_419 <-> es`, `pt_br <-> pt`, `en_us <-> en`, etc.) and streaming/row-group Parquet iteration stratified across shards; implement `asr_eval.py` scoring WER/CER (Open ASR normalizer), 10 ms / 80 ms word-timestamp F1 & boundary error against `tests/samples.json`, silence hallucination rate, and RTFx/latency/concurrency/Peak RSS over `POST /v1/audio/{transcriptions,alignments}` with mock-server unit tests.
      Verify: `make test harness`

- [x] **T6 · `crates/models/cohere_asr_v2` SentencePiece/alignment tokenizers, aligned loader, FastConformer encoder-decoder & dual alignment heads (Oracle Parity Gate)**
      Blocked by: T1, T2
      Owns: `Cargo.toml` (adding `crates/models/cohere_asr_v2`), `crates/models/cohere_asr_v2/**`
      Agent: `gemini-4-carbon` (`medium`, tokenizer/alignment numerical review) + `gemini-4-neon` (`high`, implementation)
      Gate: review
      Acceptance: Implement `#![forbid(unsafe_code)]` (except optional minimal vetted `mmap.rs`) SentencePiece `Precompiled` Darts-trie + `ByteFallback` tokenizer and `alignment_tokenizer` (100% ID parity across all 14 languages including `"ß"` casefold, Arabic decimal regex, sparse blank `14,964`, `model_max_length ~ 10^30`, and direct 6-token `[13764, ...]` prompt); implement `weights.rs` checking `(data_base + rel_start) % 16 == 0` across every GPU weight tensor (handling Nano `data_base % 16 == 8` and 2B `abs_off % 16 == 14` with aligned fallback), preferring `model.safetensors` over `fp8_scales.safetensors`, folding `BatchNorm1d` statically into `depthwise_conv`, accepting 3D BF16 and 2D quantized `pointwise_conv{1,2}`, supporting mixed `BF16/Q4/Q5/Q6/Q8G64` + additive `.bias`, and keeping tied `token_embedding` row-major gatherable; implement FastConformer encoder (with early-exit at layer `8` / `18` / `24` for forced alignment), GQA decoder with cached static cross-KV, dual alignment heads (`aux_ctc.heads.8` + `aux_ctc.boundary_head`), and Viterbi/DP aligner (`split = 2`, 80 ms fallback with `alignment_error`, CJK token timing); pass `100.0%` BF16 greedy Oracle Parity against `transformers>=5.27.0` (`dither = 0.0`) on all 28 official `tests/audio/*.wav` clips for both Nano and 2.0, synthetic misaligned shard tests (A + B), and `[4s, 34s]` batched mask-bleed invariance test.
      Verify: `cargo test -p cohere_asr_v2`

- [x] **T7 · `AsrEngine` resident scheduler, `genie transcribe` CLI, `genie plan` UMA sizing & sleep/wake wiring (`crates/engine`, `crates/genie`)**
      Blocked by: T3, T6
      Owns: `crates/engine/**`, `crates/genie/**`
      Agent: `gemini-4-neon` (`high`)
      Gate: review
      Acceptance: Implement `AsrEngine` in `crates/engine/src/asr_resident.rs` with multi-chunk encoder batching, concurrent request batching, `CancelToken` checks between audio chunks and every decoder token step, and `ModelTopology::EncoderDecoder` in `startup_log.rs`; wire `ResidentAsrEngine` in `crates/genie/src/adapter.rs`, `ModelKind::Transcription` detection and `genie generate` refusal hint in `main.rs`, `--max-audio-bytes` (`GENIE_MAX_AUDIO_BYTES`, default `100 MiB`), `ModelArchitecture::CohereAsrV2` exact ASR UMA accounting in `planner.rs` (`prefix_cache_budget = 0`, `lookup_window = 0`, excluding `fp8_scales.safetensors`), `registry.rs` sleep/wake persistence & ASR request-cost estimation, and `genie transcribe` CLI (`--language`, `--transcript-mode`, `--response-format`, `--timestamps`, `--timestamp-resolution`, `--align`); verify multi-model (`Generation` + `Decision` + `Transcription`) sleep/wake and 6-way pre-wake `400` isolation tests.
      Verify: `cargo test -p engine -p genie`

- [x] **T8 · Local Apple M5 Max conversion & validation of all 6 quantized checkpoints (`4bit`/`5bit`/`8bit-dynamic` for Nano & 2.0)**
      Blocked by: T4
      Owns: None (local conversion artifacts outside Git only; zero repository file edits)
      Agent: `gemini-4-helium` (`medium`)
      Acceptance: Convert `CohereLabs/cohere-transcribe-2.0-nano` and `CohereLabs/cohere-transcribe-2.0` on local Apple M5 Max into `q4-dynamic`, `q5-dynamic`, and `q8-dynamic` checkpoints (6 outputs total) via `tools/convert/cli.py convert`, and confirm `tools/convert/cli.py validate` reports `0` findings on all 6 outputs with 16B-aligned GPU weight offsets and intact `alignment_tokenizer/*`.
      Verify: `python3 tools/convert/cli.py validate <out-dir>` returns `0` findings for all 6 outputs.

- [x] **T9 · Local Apple M5 Max 8-variant evaluation (BF16 + 8/5/4-bit × Nano & 2.0), anti-collapse gating & `GENIE_TRACE_ATTRIBUTION` Metal optimization**
      Blocked by: T5, T7, T8
      Owns: `crates/metal/**`, `crates/models/cohere_asr_v2/**`, `crates/engine/**`, `tools/verify/**` (scoped strictly to attribution-verified hotspots)
      Agent: `gemini-4-carbon` (`high`, bottleneck & kernel direction) + `gemini-4-neon` (`high`, optimization & verification)
      Gate: review
      Acceptance: Run `tools/bench` (`asr-samples`, `open-asr`, `fleurs`, `asr-silence`, `asr-perf`) on Apple M5 Max across all 8 variants (native BF16 + `8bit`/`5bit`/`4bit-dynamic` for Nano and 2.0); confirm every quantized variant meets paired anti-collapse tolerances vs BF16 (running `--preserve-sensitive` A/B sweeps and re-validating if any variant drifts); profile `GENIE_TRACE_ATTRIBUTION=kernel:<path>` across BF16 and quantized runs (short, long, timestamped, forced-alignment, and `c = 1/4/8`), land hardware-grounded optimizations (Metal 4 TensorOps encoder projections, shared input quantization, fused Conformer Conv, `head_dim = 96/160` fast attention, single-encoder decode loop, multi-chunk batching), verify zero regressions on shipped models and all `make verify*` gates, and record clean un-instrumented RTFx, latency, concurrency, and Peak RSS.
      Verify: `make build metallib && make verify && make verify negative-control && make verify roofline && make verify roofline-negative-control` + clean `tools/bench/run.py --models cohere-transcribe-2.0-nano,cohere-transcribe-2.0 --engines genie --suites asr-samples,open-asr,fleurs,asr-silence,asr-perf` passing all anti-collapse gates.

- [x] **T10 · Documentation alignment, Living Metal KB back-propagation, full CI gates & public Hub release into `gpustack/genie`**
      Blocked by: T9
      Owns: `docs/**`, `README.md`, `tools/convert/README.md`, `tools/bench/README.md`, `.agents/skills/genie-metal-kernels-overview/**`, `specs/2026-12-19-cohere-transcribe-2-bringup.md`
      Agent: `gemini-4-helium` (`high`, docs & CI checks) + coordinator (Hub publication)
      Gate: review
      Acceptance: Update `README.md`, `docs/serve.md`, `docs/convert.md`, `docs/bench.md`, `tools/convert/README.md`, and `tools/bench/README.md` with `cohere_asr_v2`, `/v1/audio/{transcriptions,alignments}`, `genie transcribe`, `--max-audio-bytes`, converter presets, and pinned ASR suites; back-propagate verified Apple Silicon FastConformer / non-power-of-two `head_dim` / masked GroupNorm / encoder-decoder Metal findings into `.agents/skills/genie-metal-kernels-overview/`; pass full `make lint && make test && make test convert && make test harness && make verify && make verify negative-control && make verify roofline && make verify roofline-negative-control`; upload all 6 verified checkpoints publicly via `HF_TOKEN` and link them into `gpustack/genie` collection; mark spec `Status: Shipped`.
      Verify: `make lint && make test && make test convert && make test harness && make verify && make verify negative-control && make verify roofline && make verify roofline-negative-control` + HF Hub public & `gpustack/genie` collection verification.

### Test Plan

[x] I/we understand the owners of the involved components may require updates to existing tests to make this
code solid enough prior to committing the changes necessary to implement this enhancement.

#### Prerequisite testing updates

- Keep all existing workspace Rust tests (`make test`), converter tests (`make test convert`), benchmark harness tests (`make test harness`), and Metal kernel / Roofline verification suites (`make verify && make verify negative-control && make verify roofline && make verify roofline-negative-control`) green before and after every wave.
- Confirm local Apple M5 Max (`64 GiB` UMA, Metal 4) has `HF_TOKEN` configured and can launch an ephemeral `uv` Python 3.11 environment with `transformers[torch,audio]>=5.27.0` (outside the Git tree) for BF16 oracle parity generation.

#### Unit tests

- `crates/audio`: `2026-12-19` - `>= 90%` on audio decoding, resampling, Mel extraction, and chunking (16/44.1/48 kHz mono & stereo across WAV PCM16/24/F32, FLAC, MP3, M4A AAC-LC, OGG/Vorbis, and OGG/Opus; group-delay compensation; `< 2` frame `0/0` NaN guard; empty/corrupt/unsupported `AudioError` mapping; streaming compressed-silence decompression-bomb rejection; FP32 log-Mel `<= 1e-5` parity vs `transformers` at `dither = 0.0`; disjoint `[30s, 35s]` split conserving `sum(chunk_samples) == total_samples` and `(chunk_samples // 160) * 0.01s` timestamp offsets).
- `crates/metal` + `tools/verify`: `2026-12-19` - `>= 90%` on new dispatch wrappers and 100% kernel suite coverage against FP64 CPU reference + `--negative-control` (mask-zeroing Conv2d subsampling, additive-bias SwiGLU, Conformer GLU + depthwise Conv1d `k = 9` + SiLU, per-head QK-RMSNorm `width ∈ {96, 128, 160}` + NeoX RoPE, ragged/masked bidirectional attention for `head_dim ∈ {96, 128, 160}`, dense dilated Conv1d `[256, C_in, 5]` `dilation ∈ {1, 2, 4, 8}`, and utterance-wide masked `GroupNorm(1, 256)` over `(C, T_valid)`).
- `crates/models/cohere_asr_v2`: `2026-12-19` - `>= 85%` on config, tokenizers, weights, encoder/decoder, and alignment (`100%` ID parity on `tokenizer.json` and `alignment_tokenizer/tokenizer.json` across all 14 languages including German `"ß"` casefold, Arabic `\u{066B}` regex, sparse ID `14,964`, `model_max_length ~ 10^30`, and `[13764, ...]` prompt IDs; synthetic unaligned shard A `data_base % 16 == 8` and shard B `data_base % 16 == 0` with interior `abs_off % 16 == 14`; `fp8_scales.safetensors` exclusion; static `BatchNorm1d` fold; 3D BF16 and 2D quantized `pointwise_conv{1,2}` loading with `.bias` + `.biases`; encoder early-exit at layers `8`/`18`/`24`; CTC `split = 2` doubling, 80 ms fallback `alignment_error`, punctuation-only/empty text, and CJK token timing).
- `crates/server`: `2026-12-19` - `>= 90%` on audio protocol, multipart parsing, and `ModelKind::Transcription` routing (`file` preceding `model` in multipart stream; `100 MiB` `413` outer middleware reporting audio limit instead of `1 MiB`; `timestamp_granularities[]` and `timestamp_granularities`; non-`verbose_json` + `timestamp_granularities` -> `400`; empty `prompt = ""` accepted vs non-empty `prompt` / `stream = true` / invalid `language` / invalid `temperature` -> `400`; `"language": "unknown"` on auto-detect `verbose_json`; `srt` `,` vs `vtt` `.` formatting and exact `Content-Type`; `alignment_error` response field; 6-way cross-endpoint `ModelKind` mismatch `400`).
- `crates/engine` + `crates/genie`: `2026-12-19` - `>= 85%` on ASR resident scheduling, CLI parsing, planner, and registry (`genie transcribe` flags and `--align`; `genie generate` refusal hint; `--max-audio-bytes` / `GENIE_MAX_AUDIO_BYTES`; `planner.rs` zero prefix-cache/lookup-window UMA sizing excluding `fp8_scales.safetensors`; `CancelToken` abort between chunks and decoder steps).
- `tools/convert`: `2026-12-19` - `>= 90%` on `cohere_asr_v2` adapter, validator, and uploader (nested `encoder_config`/`decoder_config` layer counts; `pointwise_conv{1,2}` 3D->2D `VirtualTensorSpec` with `.bias` + `.biases`; `alignment_tokenizer/` subdirectory copy; `validate.py` positive and negative findings; ASR model-card generation).
- `tools/bench`: `2026-12-19` - `>= 90%` on `asr_eval.py` and dataset loaders (14-language FLEURS locale mapping; streaming row-group Parquet iteration; Open ASR text normalization WER/CER; 20 ms / 50 ms timestamp F1 scorer; mock-server `/v1/audio/{transcriptions,alignments}` runs).

#### Integration tests

- Multi-length batched vs single-item encoder invariance test (`[4s, 34s]`): assert encoder hidden states on valid frames agree within `max_abs_diff <= 1e-3` and greedy tokens + 10 ms word timestamps match `100%` (mask-bleed guard across Conv2d, Conformer Conv1d, bidirectional attention, and masked GroupNorm).
- Long-form multi-chunk test (`> 60 s`, `>= 3` chunks): verify disjoint quiet-point split, chunk text joining (`" "` vs `""` for CJK), timestamp continuity, and `CancelToken` mid-recording cancellation with zero GPU memory leak.
- Unified multi-model `genie serve` lifecycle test (`Generation` + `Decision` + `Transcription` attached under `--max-loaded-models 1`): verify pre-wake `400` in all 6 cross-endpoint directions without waking sleeping models, clean sleep/wake under multipart `POST /v1/audio/{transcriptions,alignments}`, and regression checks keeping shipped LLM/VLM/Clef paths green.

#### e2e tests

- **Live BF16 Oracle Parity Gate (local Apple M5 Max):** Compare Genie BF16 against `transformers>=5.27.0` (`CohereAsrV2ForConditionalGeneration` BF16) on all 28 official `tests/audio/*.wav` clips across all 14 languages (`verbatim` and `clean`, explicit and auto language) for both `cohere-transcribe-2.0-nano` and `cohere-transcribe-2.0`: `100.0%` greedy token agreement (`dither = 0.0`) and 10 ms / 80 ms word timestamp agreement within `<= 20 ms` / `<= 80 ms` against `tests/samples.json`, plus standalone `POST /v1/audio/alignments` forced-alignment verification.
- **Full 8-Variant M5 Max Anti-Collapse, Performance & Hub Publication Gate:** Convert and validate all 6 quantized checkpoints (`4bit`/`5bit`/`8bit-dynamic` for Nano and 2.0, `0` validator findings); run `tools/bench` (`asr-samples`, `open-asr`, `fleurs`, `asr-silence`, `asr-perf`) across native BF16 and all 6 quantized checkpoints on M5 Max; verify every paired WER/CER, timestamp F1, and silence hallucination gate passes; record clean un-instrumented RTFx, latency, concurrency (`c = 1/4/8`), and Peak RSS; upload all 6 verified repositories publicly via `HF_TOKEN` and confirm presence in `gpustack/genie`.

## Alternatives

- **Onboard only `cohere-transcribe-2.0-nano` or only `cohere-transcribe-2.0`:** Rejected because both checkpoints share the exact `cohere_asr_v2` architecture and tensor schema. Supporting both in one parameterized crate adds minimal code complexity while delivering both edge-class throughput (450M) and open-SOTA accuracy/code-switching (2B).
- **Use WAV-only decoding in Rust with an external `ffmpeg` subprocess fallback:** Rejected because requiring `ffmpeg` breaks Genie's self-contained single-binary distribution and causes avoidable failures on macOS hosts receiving MP3, M4A, FLAC, or OGG uploads.
- **Skip `POST /v1/audio/alignments` and `genie transcribe` to ship only `POST /v1/audio/transcriptions`:** Rejected because encoder-only forced alignment is a primary capability of Cohere Transcribe 2.0 (and early-exits the encoder at layer `8` or `18`/`24`), and a dedicated CLI command simplifies local parity testing and offline workflows.
- **Tunnel audio uploads through `/v1/chat/completions`:** Rejected because `CohereLabs/cohere-transcribe-2.0` is a dedicated speech recognition and alignment model, not a conversational LLM, and OpenAI SDKs plus macOS dictation apps expect `POST /v1/audio/transcriptions`.
- **Upload checkpoints as private first before publishing:** Rejected because local Apple M5 Max (64 GiB UMA) runs native BF16 plus all three dynamic quantized variants locally for both models, allowing full local validation and anti-collapse gating before any Hugging Face Hub upload.

## Open Questions

None at the planning stage. Exact `--preserve-sensitive` layer sets (if any dynamic 4-bit preset drifts beyond tolerance) and exact Metal 4 / Metal 3 kernel fusion boundaries for FastConformer layers will be settled empirically from Apple M5 Max parity, evaluation, and `GENIE_TRACE_ATTRIBUTION` measurements during T9.
