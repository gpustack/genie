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
- **Genie Runtime**: Iteration-level continuous batching (default `8`), Longest Prefix Match (LPM) scheduling, multi-lane DFlash2 / DFly2 speculative decoding, UMA-aware NVMe MoE & Engram streaming, native Metal vision towers, and a zero-copy radix prefix cache spanning UMA and NVMe SSD.
- **Apple AI Suite & MLX Weights**: Built on Metal (GPU) with chip-routed M1–M5 kernels and optional Core ML (ANE) prefill on Apple9, directly loading MLX-compatible (`Q4` / `Q5` / `Q6` / `Q8` / `BF16`) weights.
- **Apple Silicon Base**: Runs natively across MacBook Pro, Mac mini, Mac Studio, and Mac Pro on Unified Memory (UMA) and local NVMe SSD.

## Highlights

- **Zero-config agent serving**: `genie serve --model <dir>` or `--model-hf <repo>` automatically sizes `--context` from unified memory headroom, enables UMA-aware NVMe expert streaming when sparse-MoE weights exceed working-set memory, activates the zero-copy radix prefix cache, continuous batching (`--concurrency 8` by default), GPU residency keepalive, and `<model>/speculator/` or `<model>/dfly/` auto-discovery.
- **Native Apple Silicon Metal & ANE execution**: Ships a single binary with hardware-routed kernels across M1–M5 — Metal 4 TensorOps (`BF16` and optional `W4A8` `int8`), software-pipelined half-MMA prefill, absorbed MLA & DSA sparse attention, grouped sparse-MoE GEMV/GEMM, native multimodal vision towers, and startup-frozen Apple9 Neural Engine prefill.
- **Multi-lane DFlash2 & DFly2 speculative decoding**: Directly loads shared `BF16`/`FP8` DFlash2 drafters and bundled `DFly2` drafters, self-probing each chip's Roofline ratio to scale speculative verification automatically with lossless greedy parity.
- **Broad checkpoint compatibility**: Directly serves `mlx-community` affine group-64 checkpoints (`Q4`/`Q5`/`Q6`/`Q8`/`BF16`) and Genie dynamic checkpoints (`tools/convert`).
- **Built-in GPU verification**: Explicit, wildcard-free dispatch matrices (`crates/metal/src/nn/linear_dispatch.rs`) verified on local Apple Silicon via `make verify` against CPU references and negative controls.

## Supported Models & Hardware Requirements

Genie runs natively on Apple Silicon (`arm64`) as a single binary targeting **macOS 14.0+ (Sonoma, Metal 3.1+)**, with **macOS 26.0+ (Tahoe, Metal 4.0)** recommended for full Metal 4 TensorOps acceleration on Apple10+ (M5 / M5 Max):

> **macOS compatibility note:** macOS 26.0+ (Metal 4.0) is strongly recommended for the best performance and driver stability. macOS 15.0+ (Metal 3.2) runs the Metal 3.1 kernel library with `MTLResidencySet`, and macOS 14.0+ (Metal 3.1) runs the Metal 3.1 kernel library with a graceful residency fallback. If you experience degraded throughput or Metal driver/runtime errors on macOS 14.x or 15.x, upgrade macOS to the latest supported release.

| Model | Upstream Weights | Architecture | 4-bit Size (+Drafter) | Min / Recommended UMA | Min Free Disk | Modalities | Speculative |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Qwen4-35B-A3B** | [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) | Hybrid GDN + Block-Sparse QSA + mHC + PLE MoE (`qwen4_moe`) | ~30 GiB (+10.7 GiB PLE on SSD, +0.75 GiB DFlash2) | 32 GiB / 48–64 GiB+ | ~45 GiB | Text + Vision | DFlash2 |
| **MiniCPM5-15B-A2.5B** | [`openbmb/MiniCPM5-15B-A2.5B`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) | Sparse MoE (`minicpm5_moe`) | ~8.6 GiB | 16 GiB / 24–32 GiB+ | ~15 GiB | Text | — |
| **Inkling-2-Mini** | [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | Looped Sparse MoE (`inkling2_loop`) | ~15.7 GiB | 16 GiB (NVMe streamed) / 24–32 GiB+ | ~25 GiB | Text + Vision | DFlash2 |
| **Qwen3.8-27B** | [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) | Dense Hybrid GDN + Full Attn (`qwen3_5`) | ~19.2 GiB | 32 GiB / 48–64 GiB+ | ~30 GiB | Text + Vision | DFlash2 |
| **Hy4-Flash** | [`tencent/Hy4-flash`](https://huggingface.co/tencent/Hy4-flash) | Sparse LatentMoE + MLA/DSA + Engram (`hy_v4_flash`) | ~86 GiB (+118 GiB Engram on SSD) | 64 GiB (NVMe streamed) / 128–192 GiB | ~220 GiB | Text + Vision | DFly2 |

> Ready-to-run dynamic mixed-precision checkpoints (converted with [`tools/convert/`](./tools/convert/) and bundled with `speculator/` weights) are hosted in the [`gpustack/genie` Hugging Face collection](https://huggingface.co/collections/gpustack/genie). Standard MLX affine group-64 checkpoints (`Q4G64`–`Q8G64`, `BF16`) also work out of the box; see [Checkpoint Selection](./docs/bench.md#checkpoint-selection) for benchmark weight choices and uniform `Q4G64` vs. dynamic precision trade-offs.

## [Don't Lie with tok/s](https://x.com/theahmadosman/status/2127291450861683018)

Real-World AgentX Coding Replay (`semianalysis_cc_traces_weka_062126`, `128K` context, `c = 2`, `T = 0.6`).

[![Don't Lie with tok/s — AgentX Long-Horizon Coding Replay](./docs/assets/diagrams/bench-agentx.svg)](./docs/bench.md#dont-lie-with-toks--agentx-long-horizon-coding-replay)

See [docs/bench.md](./docs/bench.md#benchmark-results) for per-model text, multi-turn prefix-cache, speculative, and vision benchmarks (`Qwen4-35B-A3B`, `MiniCPM5-15B-A2.5B`, `Inkling-2-Mini`, `Qwen3.8-27B`), fairness methodology, and reproduction scripts.

## Quick Start

### Install

Requires Apple Silicon Mac (macOS 14.0+ compatible, macOS 26.0+ recommended) and Node.js 18+:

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

### Generate

Runs a one-shot prompt and exits without keeping the model resident in memory:

```sh
genie generate \
  --model-hf mlx-community/Qwen3.8-27B-4bit \
  --speculative-hf incoai/Qwen3.8-27B-DFlash2 \
  --prompt "Explain Metal simdgroups:" \
  --max-tokens 128
```

### Configuration

**Recommended minimum hardware**: **16 GiB Unified Memory** (8 GiB Macs do not have enough UMA headroom for these models). For coding agents, **96K–128K** context (`--context 96k` / `128k`) with `--kv-format int8` is recommended to avoid frequent context compaction.

**Tuning `--concurrency`**: `genie serve` defaults to `--concurrency 8`, which has negligible compute overhead when fewer requests are active, but pre-reserves per-slot state, lookup, capture, and SWA buffers for all 8 slots. On long-context (`96K–128K`) or tight-UMA setups (e.g., 16–64 GiB Macs running 1–2 concurrent agents), lower `--concurrency` to match your actual parallel sessions (such as `--concurrency 1` or `2`) to free unified memory for `--context auto`, keep a larger hot prefix cache, and avoid macOS memory pressure or disabling the speculative drafter.

When a sparse-MoE model (`Inkling-2-Mini`, `Hy4-Flash`) exceeds available UMA, Genie **automatically** enables NVMe expert streaming. Set `GENIE_EXPERT_CACHE_BYTES` to pin a smaller expert cache when sharing memory with an IDE/browser, or pass `--no-expert-streaming` to force full residency.

#### Recommended Coding-Agent Presets

These presets use the same `mlx-community` + `incoai` DFlash2 checkpoints reported in [Checkpoint Selection](./docs/bench.md#checkpoint-selection), plus [`inferencerlabs/Hy4-flash-MLX-Q4s`](https://huggingface.co/inferencerlabs/Hy4-flash-MLX-Q4s) for 64–512 GiB MoE deployments, so you can reproduce benchmark throughput out of the box.

- **16 GiB Mac (minimum — `Inkling-2-Mini` streamed MoE, 96K context)**:

  ```sh
  GENIE_EXPERT_CACHE_BYTES=4g genie start \
    --model-hf mlx-community/Inkling-2-Mini-4bit \
    --speculative-hf incoai/Inkling-2-Mini-DFlash2 \
    --kv-format int8 \
    --context 96k \
    --concurrency 1 \
    --temperature 0.6 --top-p 0.95 --top-k 20
  ```

- **24–32 GiB Mac (`Inkling-2-Mini` full resident, 96K–128K context)**:

  ```sh
  genie start \
    --model-hf mlx-community/Inkling-2-Mini-4bit \
    --speculative-hf incoai/Inkling-2-Mini-DFlash2 \
    --kv-format int8 \
    --context 128k \
    --concurrency 2 \
    --temperature 0.6 --top-p 0.95 --top-k 20
  ```
  *(On 32 GiB Macs, `mlx-community/Qwen3.8-27B-4bit` with `--speculative-hf incoai/Qwen3.8-27B-DFlash2` also fits with `--context 96k --kv-format int8 --concurrency 1`.)*

- **48–64 GiB Mac (`Qwen3.8-27B` 4-bit, 128K context)**:

  ```sh
  genie start \
    --model-hf mlx-community/Qwen3.8-27B-4bit \
    --speculative-hf incoai/Qwen3.8-27B-DFlash2 \
    --kv-format int8 \
    --context 128k \
    --concurrency 2 \
    --temperature 0.6 --top-p 0.95 --top-k 20 \
    --prefix-cache-disk-quota 8g
  ```
  *(64 GiB Macs can also run `inferencerlabs/Hy4-flash-MLX-Q4s` via streamed MoE with `GENIE_EXPERT_CACHE_BYTES=24g --context 96k --kv-format int8 --concurrency 1`.)*

- **96–128 GiB Mac (`Qwen3.8-27B` 8-bit at 256K context, or `Hy4-Flash` at 128K)**:

  ```sh
  genie start \
    --model-hf mlx-community/Qwen3.8-27B-8bit \
    --speculative-hf incoai/Qwen3.8-27B-DFlash2 \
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

By default, any model started with `genie` is served under the model name `genie` (override with `--served-model-name`).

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

## License

Licensed under the [MIT License](./LICENSE).
