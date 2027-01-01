# Spec: TinyASR en-ru-uk Genie Bring-Up

Status: Building
Type: Feature

## Summary

Add native Genie support for the `en-ru-uk` pack from `joeynyc/TinyASR-MLX-8bit`. The crate includes the pack configuration, token table, safetensors metadata, audio features, Zipformer encoder, TDT decoder, and Genie serving integration. It provides a CPU reference path and a Metal GPU path.

## Motivation

Genie supports Cohere ASR but has no TinyASR runtime. TinyASR uses a different encoder, transducer decoder, token representation, and audio frontend. A config-only adapter cannot provide inference.

## Proposal

Use the `tinyasr` model crate for architecture-specific execution and `crates/metal` for generic audio operators. Keep the CPU implementation as the numerical reference and use the MLX runner as an independent oracle. The Metal path caches FP32 weights on device buffers and executes the encoder and decoder through Genie's Metal runtime.

### Goals

- Parse and validate the `en-ru-uk` pack configuration and `tokens.json`.
- Inspect safetensors tensor names, shapes, dtypes, offsets, and shard alignment.
- Use aligned memory loading when the shard cannot be mapped directly.
- Build an exact greedy inference path before optimization.
- Execute the Zipformer encoder and TDT decoder on Metal with CPU parity checks.
- Transcribe long recordings in bounded chunks with low-energy boundaries, left overlap, and normalized transcript stitching.
- Expose transcription through Genie's existing audio API after inference works.

### Non-Goals

- Support every language pack in the first increment.
- Add Zapformer, beam search, streaming, speaker diarization, or forced alignment.
- Change Cohere ASR behavior or existing LLM kernels.
- Upload model weights or a new Hugging Face repository as part of the first code increment.

### User Stories

As a Genie user, I want to inspect and eventually transcribe with the `en-ru-uk` TinyASR pack so I can evaluate a native TinyASR runtime before expanding language coverage.

### Core Features & Acceptance Criteria

1. **Configuration and tokens**
   - Recognize `model_type: "tinyasr"` and the pack's `architecture` and quantization metadata.
   - Validate runtime geometry, language entries, and token count.
   - Reject missing or malformed required fields with typed errors.

2. **Weight metadata**
   - Discover `model.safetensors` and `weights.safetensors` layouts.
   - Parse tensor metadata without downloading or retaining weight payloads during inspection.
   - Validate header bounds, tensor offsets, shapes, and dtypes.
   - Report shard alignment and require aligned loading when necessary.

3. **Inference readiness**
   - Provide the audio frontend, Zipformer encoder, TDT joiner, and greedy decoder with CPU and Metal execution paths.
   - Match the MLX runner's token output on deterministic audio before adding batched or fused execution.
   - Keep model detection, planning, registry, and audio serving behind the same inference contract.

### Notes / Constraints / Caveats

- The inspected pack has 1,336 tensors and a shard with `data_base % 16 == 1`.
- TinyASR uses 80-bin Kaldi-style features, not Cohere's 128-bin frontend.
- The pack uses `model.safetensors`; other TinyASR conversions may use `weights.safetensors`.
- Model weights and audio fixtures must not be committed to the repository.
- The CLI path supports text and JSON responses only; timestamps, alignment, and other response formats are rejected.
- The Metal path currently uses FP32 dequantized weights cached on device buffers and a shape-generic FP32 matmul kernel. It does not use quantized TensorOps kernels yet.
- The CPU path is the fallback only when no Metal device is available. Metal execution errors are returned rather than silently switching to CPU.
- Metal fast-math `tanh` is clamped outside the precise range so large finite activations do not produce NaNs.
- `transcribe_pcm` accepts the decoded samples and feature extractor for long-form input. Chunks have at most 24 seconds of core audio plus 1 second of left overlap.
- Long-form chunks are decoded independently. Boundary words can be lost or duplicated, and stitched text uses normalized whitespace. Review names, numbers, and punctuation before relying on the transcript.
- The existing `transcribe` function remains the single-chunk compatibility path. Use `transcribe_pcm` for long recordings.

### Boundaries

- Keep model-specific logic in `crates/models/tinyasr`.
- Keep generic device and kernel changes in `crates/metal` only after a reuse audit.
- Preserve existing Genie APIs and model behavior.
- Do not commit without operator approval.

### Risks and Mitigations

- **Unaligned shard:** use aligned memory loading and test the fallback.
- **TDT decoding differences:** use greedy token parity as the first gate.
- **Language-specific vocabulary:** validate token IDs and language entries before decoding.
- **Scope growth:** keep Zapformer and additional packs outside the first increment.

## Design Details

The crate will separate configuration, token metadata, and weight metadata from runtime execution. This lets metadata tests run without a Metal device and gives inference code a validated input contract.

## Alternatives

Using the existing MLX Python runner avoids a native port but does not provide Genie integration. Converting TinyASR to Cohere's architecture would require a different model rather than a compatible conversion of these weights.

## Open Questions

- Should each language pack be a separate Genie model or a selectable pack within one model?
- Which quantization variants are required after the initial 8-bit pack works?

### Commands

```sh
cargo test -p tinyasr
python3 hack/lib/verify-specs.py specs/2027-01-01-tinyasr-en-ru-uk-bringup.md
```

### Project Structure

```text
crates/genie/
  Cargo.toml
  src/adapter.rs
  src/main.rs
  src/planner.rs
crates/metal/kernels/
  nn_audio.family
  nn_audio.metal
crates/models/tinyasr/
  src/audio.rs
  src/config.rs
  src/encoder.rs
  src/encoder/decoder.rs
  src/encoder/layer.rs
  src/gpu.rs
  src/gpu/decoder.rs
  src/long_form.rs
  src/tensor.rs
  src/tokenizer.rs
  src/weights.rs
  src/lib.rs
specs/2027-01-01-tinyasr-en-ru-uk-bringup.md
```

### Code Style

Follow the repository's Rust naming, error handling, formatting, and unsafe-code rules. Keep metadata parsing independent of Metal where possible.

### Implementation Plan

1. Keep configuration, token, and weight-header parsing covered by unit tests.
2. Keep the TinyASR audio frontend aligned with the MLX reference.
3. Keep CPU and Metal hidden states aligned at operator and layer checkpoints.
4. Keep TDT greedy tokens aligned between CPU and Metal.
5. Preserve planning, registry, CLI, and audio serving contracts.
6. Add quantized Metal kernels and expand to other packs after parity and benchmarks pass.

### Test Plan

- Unit-test valid and invalid pack configs and token tables.
- Unit-test safetensors headers, offsets, dtypes, and alignment.
- Run metadata inspection against the real `en-ru-uk` pack without committing weights.
- Run `cargo test -p tinyasr` for CPU and device-backed operator parity tests.
- Run `cargo clippy -p tinyasr --all-targets -- -D warnings`.
- Run `make build metallib` and the Metal verification gates.
- Compare CPU and Metal greedy transcripts on the same deterministic audio fixture.
- Test chunk planning, overlap bounds, silence handling, and normalized stitching with synthetic inputs.
- Run a full long-form recording through the CLI and audio service and inspect the beginning, end, and chunk boundaries.
