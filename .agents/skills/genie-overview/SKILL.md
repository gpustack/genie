---
name: genie-overview
description: >-
  Route Genie architecture, Rust workspace crate boundaries, Metal/ANE
  execution paths, CLI/HTTP surfaces, and repository skill workflows to their
  owning docs/, specs/, crates/, and tools/ entry points.
---

# Genie Overview

Genie is a macOS inference engine for Apple Silicon shipped as a single self-contained Rust binary with embedded Metal kernel libraries (`genie.metallib`, `genie-tensor.metallib`, and `genie-mlp-fused.metallib`).

## Architecture in Brief

1. **CLI & API Ingress (`crates/genie`, `crates/server`)**: `genie serve` / `start` / `attach` exposes OpenAI Models/Chat Completions/Responses/Audio, Anthropic Messages, and SystemOne endpoints; `genie generate` / `eval-ppl` / `transcribe` run single-prompt generation, perplexity evaluation, and ASR; `genie plan` reports UMA weight/KV/speculator capacity planning without loading full weights (including `--model-hf <owner>/<repo>[:<variant>]` GGUF variant resolution via bounded HTTP Range headers across `deepseek41`, `qwen4exp`, `hy_v4_flash`, `nemochonk`, and `muse-glimmer`). Startup probes host UMA headroom to auto-size `--context`, hot prefix cache budget, and MoE expert residency (automatically promoting fitting zero-copy GGUF MoE checkpoints to `FullResident`).
2. **Engine & Scheduling (`crates/engine`, `crates/cache`, `crates/spec`, `crates/sampling`, `crates/vision`)**: Iteration-level continuous batching (`1..=8`), EWMA latency-bounded chunked prefill with time-debt decode interleaving, Longest Prefix Match (LPM) scheduling, prefix caching across UMA and default-on NVMe SSD Cold Tier (`--no-prefix-cache-cold` disables), header-only visual planning, GPU logit sampling, and Roofline-scaled multi-lane speculative decoding (`DFlash2` including cross-format GGUF + SafeTensors, bundled `DFly2` / `DFly2.1` GGUF, `DSpark`, block-diffusion self-speculation, and embedded `MTP`).
3. **Model Implementations (`crates/models/*`)**: Model-agnostic reusable building blocks (`blocks`), hybrid Gated DeltaNet + full-attention dense/VLM models (`qwen3_5`), looped sparse-MoE + SWA/ShortConv models (`inkling2`), 512-expert LatentMoE + MLA/DSA/SWA + iHC/Engram + vision/DFly2.1 models (`hy4_flash`), hybrid sparse-MoE + GDN/QSA + gated HC + NVMe PLE models (`qwen4`), 95B LatentMoE + Rank-3 GDP + DSA + lazy Pixtral vision models (`mistral_large5`), 52L dense split-KV + image/video models (`muse_glimmer`), 763B GGUF MoE + MLA/DSA/Engram (`deepseek_v4_flash`), block-diffusion self-speculative MoE (`clover`), sparse-MoE (`minicpm5`), SystemOne decision heads (`joint_schema`), pure-Rust ASR (`cohere_asr_v2`), standalone speculative drafters (`dflash2`), and startup-calibrated Apple9+ Neural Engine FFN co-prefill (`ane`).
4. **Metal Runtime & Kernels (`crates/metal`)**: Model-agnostic device/encoder wrappers, chip-routed dispatch tables (`Apple7`–`Apple10+`, `Metal 3` & `Metal 4`), 16-format dense & fused low-bit `gate+up+SwiGLU` GGML kernels plus `Q1_0` and 2-matrix grouped MoE kernels, absorbed MLA & DSA IndexPool, 4-stream iHC/Engram apply, bounded `MoeSlotPool`, asynchronous `MTLIOCommandQueue` / `F_NOCACHE` `pread` shard transport, and `KvPagePool` / `KeepAliveController`.

Read [README.md](../../../README.md), [AGENTS.md](../../../AGENTS.md), the [UMA Model Selection Guide](../../../docs/models.md), and the [Documentation Index](../../../docs/README.md) for user guides and architecture diagrams.

## Workspace Crates & Tools

| Crate / Tool | Directory | Responsibility |
| --- | --- | --- |
| `genie` | [crates/genie](../../../crates/genie/) | Unified CLI binary (`serve`, `generate`, `plan`, `--version`), `GENIE_*` env mapping, HF Hub download, UMA auto-context and residency policy wiring |
| `server` | [crates/server](../../../crates/server/) | OpenAI (`/v1/models`, `/v1/chat/completions`, `/v1/responses`) and Anthropic (`/v1/messages`, `/v1/messages/count_tokens`) HTTP/SSE server |
| `engine` | [crates/engine](../../../crates/engine/) | Continuous batching scheduler, LPM queue ordering, resident adapters (`QwenResident`, `InklingResident`, `Hy4FlashResident`, `Qwen4Resident`, `MiniCpm5Resident`), `StartupEntryLog`, memory pressure guard |
| `metal` | [crates/metal](../../../crates/metal/) | Model-agnostic Metal device/encoder/buffer runtime, embedded metallib loader, explicit linear/MLA/MoE dispatch matrices, `KvPagePool`, `MoeSlotPool`, `MetalIoTransport` / `PreadTransport` |
| `cache` | [crates/cache](../../../crates/cache/) | Zero-copy radix prefix tree, hot UMA page accounting, TTL/LRU eviction, and optional Cold Tier NVMe store |
| `sampling` | [crates/sampling](../../../crates/sampling/) | GPU/CPU logit transforms (`temperature`, `top-k`, `top-p`, `min-p`, penalties), deterministic greedy argmax, speculative `verify_match` |
| `spec` | [crates/spec](../../../crates/spec/) | Speculative decoding policy (`Baseline -> Probe -> Decide`), `MemoryGate` headroom checks, prompt-lookup fallback, multi-lane verify bounds |
| `vision` | [crates/vision](../../../crates/vision/) | Header-only image/frame-sequence visual planner, request admission limits, pixel decode cost checks |
| `blocks` | [crates/models/blocks](../../../crates/models/blocks/) | `#![forbid(unsafe_code)]` reusable model primitives: `LoopSchedule`, UMA MoE residency planner, epoch-pinned scan-resistant `MoeLayerCache`, 4-stream `ihc`, and `engram` hashing/cache references |
| `qwen3_5` | [crates/models/qwen3_5](../../../crates/models/qwen3_5/) | Hybrid Gated DeltaNet + full-attention text & M-RoPE VLM runtime, native `mtp.*` self-speculation, `uzu` RHT checkpoints |
| `inkling2` | [crates/models/inkling2](../../../crates/models/inkling2/) | Looped sparse-MoE (`inkling2_loop`) + SWA/ShortConv + ViT runtime supporting both `FullResident` zero-copy mmap and `Streamed` NVMe expert pools |
| `hy4_flash` | [crates/models/hy4_flash](../../../crates/models/hy4_flash/) | 512-expert LatentMoE (`hy_v4_flash` MLX and zero-copy GGUF) + MLA/DSA/SWA + 4-stream iHC + NVMe `BF16` Engram + SigLIP2 / `mmproj` vision + bundled `DFly2` / `DFly2.1` GGUF drafter runtime |
| `qwen4` | [crates/models/qwen4](../../../crates/models/qwen4/) | Hybrid sparse-MoE (`qwen4_moe` SafeTensors and `qwen4exp` zero-copy GGUF + `qwen3vl_merger` `mmproj`) + GDN / block-sparse QSA + gated HC + NVMe/GPU PLE (`BF16`/`Q8_0`/`IQ4_NL`) + `tiktoken.model`/GGUF BPE tokenizer + DFlash2 runtime |
| `mistral_large5` | [crates/models/mistral_large5](../../../crates/models/mistral_large5/) | 95B LatentMoE (`nemochonk` MLX and zero-copy GGUF) + Rank-3 GDP + DSA Sparse-MQA + 3-stream wide residual + lazy Pixtral `mmproj` vision + `tekken-num3` tokenizer + native MTP / hybrid DFlash2 |
| `muse_glimmer` | [crates/models/muse_glimmer](../../../crates/models/muse_glimmer/) | 52L dense split-KV SWA-2048/NoPE (`muse-glimmer` MLX and zero-copy GGUF) + `HqK4V3` global KV + 50L image/video `mmproj` vision + hybrid DFlash2 |
| `deepseek_v4_flash` | [crates/models/deepseek_v4_flash](../../../crates/models/deepseek_v4_flash/) | 763B GGUF sparse MoE (`deepseek41`) + Absorbed MLA + DSA + NVMe `IQ4_NL` Engram + `deepseek41v` `mmproj` + `DSpark` GGUF drafter |
| `clover` | [crates/models/clover](../../../crates/models/clover/) | Block-diffusion hybrid MoE (`clover_moe`) with native zero-drafter self-speculative generation |
| `minicpm5` | [crates/models/minicpm5](../../../crates/models/minicpm5/) | Sparse-MoE (`minicpm5`) runtime with continuous batching and prefix caching |
| `cohere_asr_v2` | [crates/models/cohere_asr_v2](../../../crates/models/cohere_asr_v2/) | Pure-Rust multilingual ASR (`cohere_asr_v2`) with timestamps and forced word alignment |
| `joint_schema` | [crates/models/joint_schema](../../../crates/models/joint_schema/) | Calibrated SystemOne (`noul`/`choice`/`score`) decision head runtime (`Clef-2`, `Clef-Flash`) |
| `dflash2` | [crates/models/dflash2](../../../crates/models/dflash2/) | Standalone DFlash2 speculative drafter (`BF16`/`FP8` SafeTensors) with zero-copy `MetalVocabHead::Ggml` target vocabulary seam for hybrid GGUF + SafeTensors speculation |
| `ane` | [crates/models/ane](../../../crates/models/ane/) | Startup-calibrated Apple9+ Neural Engine FFN co-prefill lane (`--no-ane-accelerate` opt-out, pure GPU on Apple7/8 and sparse-MoE) |
| `tools/verify` | [tools/verify](../../../tools/verify/) | Shipped Metal kernel correctness and `--negative-control` verification runner against embedded `.metallib` archives (`make verify`, `make verify negative-control`) |
| `tools/convert` | [tools/convert](../../../tools/convert/) | Safetensors quantization/conversion, `--preserve-sensitive`, portable tokenizer/model-card packaging, and validation-gated HF Hub upload toolkit ([tools/convert/README.md](../../../tools/convert/README.md), [docs/convert.md](../../../docs/convert.md)) |
| `tools/bench` | [tools/bench](../../../tools/bench/) | Cross-engine benchmark & time-bounded accuracy eval harness (`prefill`/`decode`/`cached`/`concurrent`/`multiturn`/`vision`/`agentx` + `seceval`/`humaneval`/`math500`/`aime2024`; [tools/bench/README.md](../../../tools/bench/README.md), [docs/bench.md](../../../docs/bench.md)) |
| `tools/report` | [tools/report](../../../tools/report/) | Pure-stdlib external evaluation & leaderboard reporting toolkit (`sync`/`plan`/`run`/`summarize`/`submit`, PII & metadata audit gates; [tools/report/README.md](../../../tools/report/README.md), `make test report`) |

## Repository Skill Routing

| Task | Repository Skill |
| --- | --- |
| Route Genie architecture, crates, docs, and skills | [genie-overview](SKILL.md) |
| Read, write, tune, debug, or back-propagate Apple Silicon Metal kernels | [genie-metal-kernels-overview](../genie-metal-kernels-overview/SKILL.md) |
| Onboard a new Hugging Face / MLX model architecture or speculator | [genie-model-bringup](../genie-model-bringup/SKILL.md) |
| Review a branch or pull-request diff (`Standards` + `Spec`) | [genie-code-review](../genie-code-review/SKILL.md) |
| File a GitHub issue or open a pull request | [genie-issue-pr](../genie-issue-pr/SKILL.md) |
| Run explicit-only SemVer2 release preflight, packaging, tagging, or publication | [genie-release](../genie-release/SKILL.md) |
| Run explicit-only external evaluation reporting, bundle audit, and gated leaderboard upload | [genie-report](../genie-report/SKILL.md) |

## Contributor Invariants

- Keep scheduling in `crates/engine`, model-agnostic device access and shape-parameterized kernels in `crates/metal`, and architecture-specific glue inside `crates/models/<model>/`.
- Enforce `#![forbid(unsafe_code)]` across workspace crates (only checked, module-local FFI/Metal boundaries in `crates/metal` and `crates/models/ane` may opt back in).
- Never mutate a tuned Metal kernel or dispatch cutoff in place for one model shape without shape-/tier-gating and `make verify` + benchmark regression evidence.
- Keep CPU, mock, GPU, and benchmark evidence strictly distinct, and never commit local paths, credentials, host identifiers, or timestamps into repository prose.
- Align touched docs and tool READMEs (`tools/convert/README.md`, `tools/bench/README.md`, `docs/*.md`, and generated checkpoint `README.md`) in the same change as code changes so flags, datasets, and provenance never drift.
