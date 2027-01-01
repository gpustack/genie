# Spec: TinyASR en-ru-uk Genie Bring-Up

Status: Planned
Type: Feature

## Summary

Add native Genie support for the `en-ru-uk` pack from `joeynyc/TinyASR-MLX-8bit`. The first increment validates the pack configuration, token table, and safetensors metadata. Later increments add audio features, the Zipformer encoder, TDT decoding, and Genie serving integration.

## Motivation

Genie supports Cohere ASR but has no TinyASR runtime. TinyASR uses a different encoder, transducer decoder, token representation, and audio frontend. A config-only adapter cannot provide inference.

## Proposal

Create a `tinyasr` model crate and integrate it with Genie after each increment passes metadata, CPU parity, and device tests. Use the Telegram checkpoint and the dkaraush Rust implementation as references, with the MLX runner as a numerical oracle.

### Goals

- Parse and validate the `en-ru-uk` pack configuration and `tokens.json`.
- Inspect safetensors tensor names, shapes, dtypes, offsets, and shard alignment.
- Use aligned memory loading when the shard cannot be mapped directly.
- Build an exact greedy inference path before optimization.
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
   - Add the audio frontend, Zipformer encoder, TDT joiner, and greedy decoder in separate tested increments.
   - Match the MLX runner's token output on deterministic audio before adding batched or fused execution.
   - Integrate model detection, planning, registry, and audio serving only after inference passes.

### Notes / Constraints / Caveats

- The inspected pack has 1,336 tensors and a shard with `data_base % 16 == 1`.
- TinyASR uses 80-bin Kaldi-style features, not Cohere's 128-bin frontend.
- The pack uses `model.safetensors`; other TinyASR conversions may use `weights.safetensors`.
- Model weights and audio fixtures must not be committed to the repository.
- The initial CLI path supports text and JSON responses only; timestamps, alignment, and other response formats are rejected.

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
crates/models/tinyasr/
  src/audio.rs
  src/config.rs
  src/encoder.rs
  src/encoder/decoder.rs
  src/encoder/layer.rs
  src/tensor.rs
  src/tokenizer.rs
  src/weights.rs
  src/lib.rs
specs/2027-01-01-tinyasr-en-ru-uk-bringup.md
```

### Code Style

Follow the repository's Rust naming, error handling, formatting, and unsafe-code rules. Keep metadata parsing independent of Metal where possible.

### Implementation Plan

1. Add configuration, token, and weight-header parsing with unit tests.
2. Add the TinyASR audio frontend and compare features with the MLX runner.
3. Add the Zipformer encoder and compare hidden states.
4. Add TDT greedy decoding and compare tokens.
5. Integrate planning, registry, CLI, and audio serving.
6. Benchmark and expand to other packs only after parity passes.

### Test Plan

- Unit-test valid and invalid pack configs and token tables.
- Unit-test safetensors headers, offsets, dtypes, and alignment.
- Run metadata inspection against the real `en-ru-uk` pack without committing weights.
- Add CPU and Metal parity tests as inference components land.
