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
- **Broad checkpoint compatibility**: Directly serves `mlx-community` affine group-64 checkpoints (`Q4`/`Q5`/`Q6`/`Q8`/`BF16`) and Genie dynamic checkpoints (`tools/convert`).
- **Built-in GPU verification**: Explicit, wildcard-free dispatch matrices (`crates/metal/src/nn/linear_dispatch.rs`) verified on local Apple Silicon via `make verify` against CPU references and negative controls.

## Supported Models & Hardware Requirements

Genie supports the following upstream model architectures on Apple Silicon (`arm64`, macOS 11+):

| Model | Upstream Weights | Architecture | 4-bit Size (+Drafter) | Min / Recommended UMA | Min Free Disk | Modalities | Speculative |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Inkling-2-Mini** | [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | Looped Sparse MoE (`inkling2_loop`) | ~15.7 GiB | 16 GiB (NVMe streamed) / 24–32 GiB+ | ~25 GiB | Text + Vision | DFlash2 |
| **Qwen3.8-27B** | [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) | Dense Hybrid GDN + Full Attn (`qwen3_5`) | ~19.2 GiB | 32 GiB / 48–64 GiB+ | ~30 GiB | Text + Vision | DFlash2 |
| **Hy4-Flash** | [`tencent/Hy4-flash`](https://huggingface.co/tencent/Hy4-flash) | Sparse LatentMoE + MLA/DSA + Engram (`hy_v4_flash`) | ~86 GiB (+118 GiB Engram on SSD) | 64 GiB (NVMe streamed) / 128–192 GiB | ~220 GiB | Text + Vision | DFly2 |

> Ready-to-run dynamic mixed-precision checkpoints (converted with [`tools/convert/`](./tools/convert/) and bundled with `speculator/` weights) are hosted in the [`gpustack/genie` Hugging Face collection](https://huggingface.co/collections/gpustack/genie). Standard MLX affine group-64 checkpoints (`Q4G64`–`Q8G64`, `BF16`) also work out of the box; see [Checkpoint Selection](./docs/bench.md#checkpoint-selection) for benchmark weight choices and uniform `Q4G64` vs. dynamic precision trade-offs.

## Benchmarks

### Inkling-2-Mini (4-bit Looped MoE) — Apple M5 Max & M2 Ultra

[![Inkling-2-Mini (4-bit Looped MoE) Dual-Chip Benchmark](./docs/assets/diagrams/bench-inkling2-mini.svg)](./docs/bench.md#inkling-2-mini-4-bit-looped-moe-inkling2_loop--apple-m5-max)

### Qwen3.8-27B (4-bit) — Apple M5 Max & M2 Ultra

[![Qwen3.8-27B (4-bit) Dual-Chip Benchmark](./docs/assets/diagrams/bench-qwen3.8-27b.svg)](./docs/bench.md#apple-m5-max-64-gib-unified-memory-40-gpu-cores)

See [docs/bench.md](./docs/bench.md#benchmark-results) for full tables and reproduction scripts.

## Quick Start

### Install

Requires Apple Silicon Mac (macOS 11+) and Node.js 18+:

```sh
npm install -g --ignore-scripts @gpustack/genie
# or: pnpm add -g --ignore-scripts @gpustack/genie
```

### Start (in Background)

```sh
genie start \
  --model-hf mlx-community/Qwen3.8-27B-4bit \
  --speculative-hf incoai/Qwen3.8-27B-DFlash2

genie ps       # status, PID, endpoint, and log path
genie logs -f  # stream logs
genie stop     # stop the service
```

### Serve (in Foreground)

```sh
genie serve \
  --model-hf mlx-community/Qwen3.8-27B-4bit \
  --speculative-hf incoai/Qwen3.8-27B-DFlash2
# or a dynamic-precision checkpoint with bundled speculator:
genie serve --model-hf gpustack/Qwen3.8-27B-Coder390-MLX-4bit-dynamic
# or from a local checkpoint directory:
genie serve --model /path/to/checkpoint
```

Binds `0.0.0.0:8000` by default, sizes `--context` automatically from UMA headroom, enables radix prefix caching, and auto-loads bundled `<model>/speculator/` or `<model>/dfly/` when `--speculative-hf` is not set.

### Configuration

**Recommended minimum hardware**: **16 GiB Unified Memory** (8 GiB Macs do not have enough UMA headroom for these models). For coding agents, **96K–128K** context (`--context 96k` / `128k`) with `--kv-format int8` is recommended to avoid frequent context compaction.

When a sparse-MoE model (`Inkling-2-Mini`, `Hy4-Flash`) exceeds available UMA, Genie **automatically** enables NVMe expert streaming. Set `GENIE_EXPERT_CACHE_BYTES` to pin a smaller expert cache when sharing memory with an IDE/browser, or pass `--no-expert-streaming` to force full residency.

#### Recommended Coding-Agent Presets

These presets use dynamic mixed-precision checkpoints from [`gpustack/genie`](https://huggingface.co/collections/gpustack/genie) (bundled `speculator/`) for coding-agent output quality and [`inferencerlabs/Hy4-flash-MLX-Q4s`](https://huggingface.co/inferencerlabs/Hy4-flash-MLX-Q4s) (bundled `dfly/`) for `Hy4-Flash`. To run the uniform 4-bit MLX + `incoai` DFlash2 pairs used in benchmarks (e.g., to enable Apple9+ ANE prefill on `Qwen3.8-27B`), see [Checkpoint Selection](./docs/bench.md#checkpoint-selection).

- **16 GiB Mac (minimum — `Inkling-2-Mini` streamed MoE, 96K context)**:

  ```sh
  GENIE_EXPERT_CACHE_BYTES=4g genie start \
    --model-hf gpustack/Inkling-2-Mini-MLX-4bit-dynamic \
    --kv-format int8 \
    --context 96k \
    --concurrency 1 \
    --temperature 0.6 --top-p 0.95 --top-k 20
  ```
  *(Uniform 4-bit alternative: `--model-hf mlx-community/Inkling-2-Mini-4bit --speculative-hf incoai/Inkling-2-Mini-DFlash2`.)*

- **24–32 GiB Mac (`Inkling-2-Mini` full resident, 96K–128K context)**:

  ```sh
  genie start \
    --model-hf gpustack/Inkling-2-Mini-MLX-4bit-dynamic \
    --kv-format int8 \
    --context 128k \
    --concurrency 2 \
    --temperature 0.6 --top-p 0.95 --top-k 20
  ```
  *(On 32 GiB Macs, `Qwen3.8-27B` 4-bit — `mlx-community/Qwen3.8-27B-4bit` with `--speculative-hf incoai/Qwen3.8-27B-DFlash2`, or `gpustack/Qwen3.8-27B-Coder390-MLX-4bit-dynamic` — also fits with `--context 96k --kv-format int8 --concurrency 1`.)*

- **48–64 GiB Mac (`Qwen3.8-27B` 4-bit, 128K context)**:

  ```sh
  genie start \
    --model-hf gpustack/Qwen3.8-27B-Coder390-MLX-4bit-dynamic \
    --kv-format int8 \
    --context 128k \
    --concurrency 2 \
    --temperature 0.6 --top-p 0.95 --top-k 20 \
    --prefix-cache-disk-quota 8g
  ```
  *(Swap `--model-hf mlx-community/Qwen3.8-27B-4bit --speculative-hf incoai/Qwen3.8-27B-DFlash2` for uniform `Q4G64` with Apple9+ ANE prefill; 64 GiB Macs can also run `inferencerlabs/Hy4-flash-MLX-Q4s` via streamed MoE with `GENIE_EXPERT_CACHE_BYTES=24g --context 96k --kv-format int8 --concurrency 1`.)*

- **96–128 GiB Mac (`Qwen3.8-27B` 5-bit at 256K context, or `Hy4-Flash` at 128K)**:

  ```sh
  genie start \
    --model-hf gpustack/Qwen3.8-27B-Coder390-MLX-5bit-dynamic \
    --kv-format int8 \
    --context 256k \
    --concurrency 4 \
    --temperature 0.6 --top-p 0.95 --top-k 20 \
    --prefix-cache-disk-quota 8g
  ```
  *(Or run `--model-hf inferencerlabs/Hy4-flash-MLX-Q4s --kv-format int8 --context 128k --concurrency 2`.)*

- **192–512 GiB Mac (`Hy4-Flash` full resident, 128K–256K context)**:

  ```sh
  genie start \
    --model-hf inferencerlabs/Hy4-flash-MLX-Q4s \
    --kv-format int8 \
    --context 256k \
    --concurrency 4 \
    --temperature 0.6 --top-p 0.95 --top-k 20
  ```

See [docs/serve.md](./docs/serve.md#server-flags) or run `genie --help` for all flags, environment variables, and tuning details.

### Connect Coding Agents & SDKs

- **Claude Code (`~/.claude/settings.json`)**:

  ```json
  {
    "env": {
      "ANTHROPIC_BASE_URL": "http://127.0.0.1:8000",
      "ANTHROPIC_AUTH_TOKEN": "local",
      "ANTHROPIC_MODEL": "genie"
    }
  }
  ```

- **Codex (`~/.codex/config.toml`)**:

  ```toml
  model = "genie"
  model_provider = "genie"

  [model_providers.genie]
  name = "Genie"
  base_url = "http://127.0.0.1:8000/v1"
  wire_api = "responses"
  requires_openai_auth = true
  ```

- **Pi (`~/.pi/agent/models.json`)**:

  ```json
  {
    "providers": {
      "genie": {
        "api": "openai-completions",
        "baseUrl": "http://127.0.0.1:8000/v1",
        "apiKey": "local",
        "models": [
          {
            "id": "genie",
            "reasoning": true,
            "contextWindow": 131072,
            "promptCache": { "short": 1800 }
          }
        ]
      }
    }
  }
  ```

- **OpenAI API / Single-Prompt CLI**:

  ```sh
  curl -s http://127.0.0.1:8000/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"genie","messages":[{"role":"user","content":"Hello!"}],"stream":true}'

  genie generate --model-hf gpustack/Qwen3.8-27B-Coder390-MLX-4bit-dynamic --prompt "Explain Metal simdgroups:" --max-tokens 128
  ```

> OpenAI-compatible clients (`OPENAI_BASE_URL` / `base_url`) require the `/v1` suffix (`http://127.0.0.1:8000/v1`), whereas Anthropic clients (`ANTHROPIC_BASE_URL`) omit `/v1`.

## License

Licensed under the [MIT License](./LICENSE).
