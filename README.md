# Genie

[![License](https://img.shields.io/badge/License-MIT-5b4b9e)](./LICENSE)
[![Platform](https://img.shields.io/badge/Apple_Silicon-macOS_arm64-2e7d9b)](./docs/serve.md)
[![Documentation](https://img.shields.io/badge/Docs-Guides_&_Benchmarks-2e7d9b)](./docs/README.md)

<img src="./docs/assets/logo.png" width="100" height="100" alt="Genie logo">

Genie is an ultra-fast local LLM inference engine built specifically for Apple Silicon. It ships as a single self-contained binary with compiled Metal kernel libraries embedded directly inside—no external shared libraries and zero configuration required to start serving local models and coding agents.

Read the [Serving Guide](./docs/serve.md), [Benchmarking Guide](./docs/bench.md), and [Documentation Index](./docs/README.md) for full details.

## Architecture

![Genie Architecture Overview](./docs/assets/diagrams/architecture.svg)

- **Clients & Agents**: OpenAI Chat/Responses, Anthropic Messages (Claude Code / Codex CLI), and local CLI streaming text and vision from a single binary.
- **Genie Runtime**: Iteration-level continuous batching (`1..=8`), Longest Prefix Match (LPM) scheduling, multi-lane DFlash2 / DFly2 speculative decoding, UMA-aware NVMe MoE & Engram streaming, native Metal vision towers, and a zero-copy radix prefix cache spanning UMA and NVMe SSD.
- **Apple AI Suite & MLX Weights**: Built on Metal (GPU) with chip-routed M1–M5 kernels and optional Core ML (ANE) prefill on Apple9, directly loading MLX-compatible (`Q4` / `Q5` / `Q6` / `Q8` / `BF16`) weights.
- **Apple Silicon Base**: Runs natively across MacBook Pro, Mac mini, Mac Studio, and Mac Pro on Unified Memory (UMA) and local NVMe SSD.

## Highlights

- **Zero-config agent serving**: `genie serve --model <dir>` or `--model-hf <repo>` automatically sizes `--context` from unified memory headroom, enables UMA-aware NVMe expert streaming when sparse-MoE weights exceed working-set memory, activates the zero-copy radix prefix cache, continuous batching (`--concurrency 1..=8`), GPU residency keepalive, and `<model>/speculator/` or `<model>/dfly/` auto-discovery.
- **Native Apple Silicon Metal & ANE execution**: Ships a single binary with hardware-routed kernels across M1–M5 — Metal 4 TensorOps (`BF16` and optional `W4A8` `int8`), software-pipelined half-MMA prefill, absorbed MLA & DSA sparse attention, grouped sparse-MoE GEMV/GEMM, native multimodal vision towers, and startup-frozen Apple9 Neural Engine prefill.
- **Multi-lane DFlash2 & DFly2 speculative decoding**: Directly loads shared `BF16`/`FP8` DFlash2 drafters and bundled `DFly2` drafters, self-probing each chip's Roofline ratio to scale speculative verification automatically with lossless greedy parity.
- **Broad checkpoint compatibility**: Directly serves `mlx-community` affine group-64 checkpoints (`Q4`/`Q5`/`Q6`/`Q8`/`BF16`), Genie dynamic checkpoints (`tools/convert`), and `uzu` Block-32 Hadamard checkpoints.
- **Built-in GPU verification**: Explicit, wildcard-free dispatch matrices (`crates/metal/src/nn/linear_dispatch.rs`) verified on local Apple Silicon via `make verify` against CPU references and negative controls.

## Supported Models

Genie supports the following official upstream model architectures and checkpoints on Hugging Face (compatible affine group-64 MLX, Genie dynamic, and `uzu` quantizations of these architectures are loaded directly):

| Model | Upstream Weights (Hugging Face) | Architecture (`model_type`) | Modalities | Continuous Batching & Prefix Cache | Speculative Decoding |
| --- | --- | --- | --- | --- | --- |
| **Hy4-Flash** | [`tencent/Hy4-flash`](https://huggingface.co/tencent/Hy4-flash) | Sparse LatentMoE (512E top-16) + MLA/DSA/SWA + iHC/Engram (`hy_v4_flash`) | Text + Vision | Yes | DFly2 (bundled) |
| **Inkling-2-Mini** | [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | Looped Sparse MoE + SWA/ShortConv (`inkling2_loop`) | Text + Vision | Yes | DFlash2 |
| **Qwen3.8-27B** | [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) | Dense Hybrid GDN + Full Attn (`qwen3_5`) | Text + Vision | Yes | DFlash2 |

> Compatible quantizations (`Q4G64`, `Q5G64`, `Q6G64`, `Q8G64`, mixed `BF16`, and `uzu` Block-32 Hadamard checkpoints — including [`inferencerlabs/Hy4-flash-MLX-Q4s`](https://huggingface.co/inferencerlabs/Hy4-flash-MLX-Q4s) with NVMe-streamed Engram tables and bundled `dfly/` drafter) can be served directly via `--model` / `--model-hf`, or converted from upstream weights with [docs/convert.md](./docs/convert.md).

## Benchmarks

### Inkling-2-Mini (4-bit Looped MoE) — Apple M5 Max & M2 Ultra

[![Inkling-2-Mini (4-bit Looped MoE) Dual-Chip Benchmark](./docs/assets/diagrams/bench-inkling2-mini.svg)](./docs/bench.md#inkling-2-mini-4-bit-looped-moe-inkling2_loop--apple-m5-max)

### Qwen3.8-27B (4-bit) — Apple M5 Max & M2 Ultra

[![Qwen3.8-27B (4-bit) Dual-Chip Benchmark](./docs/assets/diagrams/bench-qwen3.8-27b.svg)](./docs/bench.md#apple-m5-max-64-gib-unified-memory-40-gpu-cores)

See [docs/bench.md](./docs/bench.md#benchmark-results) for full tables, the [Engine Factory Defaults & Alignment Matrix](./docs/bench.md#engine-factory-defaults--alignment-matrix), and the [Comparison Labeling Convention](./docs/bench.md#comparison-labeling-convention).

## Quick Start

### Install via npm

Requires macOS on Apple Silicon (`arm64`, macOS 11+) and Node.js 18+:

```sh
npm install -g --ignore-scripts @gpustack/genie
# or: pnpm add -g --ignore-scripts @gpustack/genie
# or run directly without installing:
npx @gpustack/genie --version
```

### Build from Source

Requires macOS on Apple Silicon with Rust and the Xcode Metal Toolchain (`xcodebuild -downloadComponent MetalToolchain`):

```sh
make build
# Release binary: target/release/genie
```

To build the standalone release tarball and local `@gpustack/genie` npm package:

```sh
make package
# Or install the local npm package globally:
make package install
```

### Serve a Model (Zero-Config Agent Ready)

Point `genie serve` at a local directory or directly at a Hugging Face Hub repository (`--model-hf` downloads via `hf-hub` / Xet into the standard `~/.cache/huggingface/hub` cache):

```sh
genie serve --model /path/to/qwen3.8-27b-4bit
# or download directly from Hugging Face Hub (supports optional /subdir and @revision):
genie serve --model-hf gpustack/Qwen3.8-27B-Coder390/q5-dynamic
# optionally pair with a separate Hugging Face DFlash2 drafter:
genie serve --model-hf owner/model --speculative-hf owner/drafter
```

Genie automatically computes a 1024-aligned `--context` from available unified memory, enables the hot radix prefix cache, serves up to `8` concurrent requests, and loads `/path/to/qwen3.8-27b-4bit/speculator/` if present.

### Connect Coding Agents & SDKs

- **Claude Code (Anthropic Messages API)**:

  ```sh
  ANTHROPIC_BASE_URL=http://127.0.0.1:8000 \
  ANTHROPIC_API_KEY=local \
  claude --model qwen3.8-27b-4bit
  ```

- **OpenAI Chat Completions / Responses API**:

  ```sh
  curl -s http://127.0.0.1:8000/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"qwen3.8-27b-4bit","messages":[{"role":"user","content":"Hello!"}],"stream":true}'
  ```

- **Single-Prompt CLI Generation**:

  ```sh
  genie generate --model /path/to/qwen3.8-27b-4bit --prompt "Explain Metal simdgroups:" --max-tokens 128
  ```

## Documentation

- [Documentation Index](./docs/README.md)
- [Serving and Generation](./docs/serve.md) — full CLI flags, environment variables, and OpenAI / Anthropic HTTP API reference
- [Model Conversion](./docs/convert.md) — quantization presets, AWQ calibration, and drafter bundling
- [Benchmarking & Results](./docs/bench.md) — cross-engine methodology, factory-default matrix, and dual-chip results
- [Kernel Verification Tool (`tools/verify`)](./tools/verify/README.md) — local Metal GPU verification suites
- [Contributing](./CONTRIBUTING.md) — build, lint, test, and release gates (`make help`)

## License

Licensed under the [MIT License](./LICENSE).
