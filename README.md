# Genie

[![License](https://img.shields.io/badge/License-MIT-5b4b9e)](./LICENSE)
[![Platform](https://img.shields.io/badge/Apple_Silicon-macOS_arm64-2e7d9b)](./docs/serve.md)
[![Documentation](https://img.shields.io/badge/Docs-Guides_&_Benchmarks-2e7d9b)](./docs/README.md)

<img src="./docs/assets/logo.png" width="100" height="100" alt="Genie logo">

Genie is a local LLM inference engine built for Apple Silicon. It ships as a single self-contained binary with embedded Metal kernel libraries—no external runtime dependencies and zero configuration required for local models and coding agents.

See the [Serving Guide](./docs/serve.md), [Benchmarking Guide](./docs/bench.md), and [Documentation Index](./docs/README.md) for full details.

## Architecture

![Genie Architecture Overview](./docs/assets/diagrams/architecture.svg)

- **Clients & Agents**: OpenAI Chat/Responses, Anthropic Messages (Claude Code / Codex / Pi), and local CLI for text and vision.
- **Genie Runtime**: On-demand multi-model wake (`attach` / `detach` over local UDS), continuous batching (`--concurrency 8`), LPM scheduling, multi-lane DFlash2 / DFly2 speculative decoding, UMA-aware NVMe MoE & Engram streaming, native Metal vision towers, and a zero-copy UMA + NVMe radix prefix cache.
- **Apple AI Suite & MLX Weights**: Chip-routed Metal kernels across M1–M5 (Metal 4 TensorOps on Apple10+, optional Core ML ANE prefill on Apple9), directly loading MLX-compatible (`Q4` / `Q5` / `Q6` / `Q8` / `BF16`) weights.
- **Apple Silicon Base**: Runs natively on MacBook Pro, Mac mini, Mac Studio, and Mac Pro Unified Memory (UMA) and local NVMe SSD.

## Highlights

- **On-demand multi-model serving**: Boot empty with `0 B` GPU memory, `genie attach` multiple checkpoints with per-model flags, and let Genie wake, queue, and serialize Metal switches automatically by request `model` name.
- **Zero-config Apple Silicon tuning**: Auto-sizes `--context` from UMA headroom, enables NVMe expert streaming when sparse-MoE weights exceed working memory, activates the UMA + SSD radix prefix cache (`8 GiB` per-model SSD default), and auto-loads bundled `speculator/` or `dfly/` drafters.
- **Native Metal 4 & multi-lane speculation**: Chip-routed M1–M5 kernels (Metal 4 `BF16` / `W4A8` TensorOps, absorbed MLA & DSA sparse attention, grouped MoE GEMV/GEMM) paired with Roofline-scaled DFlash2 / DFly2 speculative verification at lossless greedy parity.
- **Direct MLX & dynamic checkpoint support**: Serves `mlx-community` affine group-64 checkpoints (`Q4G64`–`Q8G64`, `BF16`) and Genie dynamic checkpoints ([`tools/convert/`](./tools/convert/)) out of the box.
- **Hardware-verified kernels**: Explicit, wildcard-free dispatch tables (`crates/metal/src/nn/linear_dispatch.rs`) verified on Apple Silicon via `make verify` against CPU references and negative controls.

## Supported Models & Hardware Requirements

Requires Apple Silicon (`arm64`) on **macOS 14.0+ (Sonoma, Metal 3.1+)**; **macOS 26.0+ (Tahoe, Metal 4.0)** is strongly recommended for Metal 4 TensorOps on Apple10+ (M5 / M5 Max) and driver stability.

| Model | Upstream Weights | Architecture | 4-bit Size (+Drafter) | Min / Recommended UMA | Min Free Disk | Modalities | Speculative |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Qwen4-35B-A3B** | [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) | Hybrid GDN + Block-Sparse QSA + mHC + PLE MoE (`qwen4_moe`) | ~30 GiB (+10.7 GiB PLE on SSD, +0.75 GiB DFlash2) | 32 GiB / 48–64 GiB+ | ~45 GiB | Text + Vision | DFlash2 |
| **MiniCPM5-15B-A2.5B** | [`openbmb/MiniCPM5-15B-A2.5B`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) | Sparse MoE (`minicpm5_moe`) | ~8.6 GiB | 16 GiB / 24–32 GiB+ | ~15 GiB | Text | — |
| **Inkling-2-Mini** | [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | Looped Sparse MoE (`inkling2_loop`) | ~15.7 GiB | 16 GiB (NVMe streamed) / 24–32 GiB+ | ~25 GiB | Text + Vision | DFlash2 |
| **Qwen3.8-27B** | [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) | Dense Hybrid GDN + Full Attn (`qwen3_5`) | ~19.2 GiB | 32 GiB / 48–64 GiB+ | ~30 GiB | Text + Vision | DFlash2 |
| **Hy4-Flash** | [`tencent/Hy4-flash`](https://huggingface.co/tencent/Hy4-flash) | Sparse LatentMoE + MLA/DSA + Engram (`hy_v4_flash`) | ~86 GiB (+118 GiB Engram on SSD) | 64 GiB (NVMe streamed) / 128–192 GiB | ~220 GiB | Text + Vision | DFly2 |

> Ready-to-run dynamic checkpoints (with bundled `speculator/` weights) are hosted in the [`gpustack/genie` Hugging Face collection](https://huggingface.co/collections/gpustack/genie). Standard `mlx-community` group-64 checkpoints also work directly; see [Checkpoint Selection](./docs/bench.md#checkpoint-selection) for precision trade-offs.

## [Don't Lie with tok/s](https://x.com/theahmadosman/status/2127291450861683018)

Real-World AgentX Coding Replay (`semianalysis_cc_traces_weka_062126`, `128K` context, `c = 2`, `T = 0.6`).

[![Don't Lie with tok/s — AgentX Long-Horizon Coding Replay](./docs/assets/diagrams/bench-agentx.svg)](./docs/bench.md#dont-lie-with-toks--agentx-long-horizon-coding-replay)

See [docs/bench.md](./docs/bench.md#benchmark-results) for per-model text, prefix-cache, speculative, and vision benchmarks and reproduction scripts.

## Quick Start

### Install

Requires an Apple Silicon Mac (macOS 14.0+ compatible, macOS 26.0+ recommended) and Node.js 18+:

```sh
npm install -g --ignore-scripts @gpustack/genie
# or: pnpm add -g --ignore-scripts @gpustack/genie
```

### Start (Background) & Multi-Model Wake

```sh
# Start empty in the background (0 GPU memory at boot; auto-starts on login):
genie start --port 8000

# Attach models for on-demand wake (persisted across restarts; add --preload to load immediately):
genie attach --served-model-name qwen4 --model-hf gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic
genie attach --served-model-name inkling2 --model-hf gpustack/Inkling-2-Mini-MLX-4bit-dynamic

# Or start directly with a single preloaded model (served under model name "genie"):
# genie start --model-hf gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic

genie ps -w                              # live CPU/GPU/UMA/SSD dashboard + attached models
genie logs -f                            # stream logs and download progress
genie model ls                           # list cached models (`genie model rm <name>` / `--all`)
genie cache ls                           # list SSD prefix caches (`genie cache rm <id>` / `--all`)
genie detach --served-model-name inkling2 # unload & detach one model (or `genie detach --all`)
genie stop                               # stop the background service
```

```text
Genie 0.3.0 (4b2db690)  •  Apple M5 Max (40c GPU, 64.00G UMA)  [22:37:45]
──────────────────────────────────────────────────────────────────────────────────────────────────
  CPU  [                    0.0%]  genie 0.2%  load 3.87 3.21 2.49
  GPU  [||||||||||||||||| 100.0%]  rend 30%  tile 8%
  MEM  [|||||||||          52.2%]  33.43G/64.00G  (GPU 33.43G, RSS 1.42G)
  SSD  [||||||||||||       68.5%]  1.24T/1.81T  (cache 4.57G, 19 entries, 277 chunks)

  PID    MODE        AUTO  STATE    CPU%    RSS  TIME+  ENDPOINT      MODEL
  32872  foreground  no    running  0.2%  1.42G  02:15  0.0.0.0:8000  2 attached (1 loaded)

  ATTACHED MODEL  STATE     REQ     CTX     UMA  IDLE  SOURCE
  inkling2        loaded      1  131072  32.68G   11s  hf:gpustack/Inkling-2-Mini-MLX-4bit-dynamic
  qwen4           sleeping    0  131072       -   44s  hf:gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic

──────────────────────────────────────────────────────────────────────────────────────────────────
  Cold cache: ~/.cache/genie/prefix-cache  •  Tip: `genie ps -w` for live refresh
```

### Serve (Foreground)

```sh
genie serve                                                           # empty boot for `genie attach`
genie serve --model-hf gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic        # single HF checkpoint
genie serve --model /path/to/checkpoint                               # local checkpoint directory
```

Binds `0.0.0.0:8000` by default, auto-sizes `--context` from UMA headroom, enables the UMA + SSD radix prefix cache, and auto-loads bundled `speculator/` or `dfly/` drafters.

### Generate

Run a one-shot prompt and exit without keeping weights resident:

```sh
genie generate \
  --model-hf mlx-community/Qwen3.8-27B-4bit \
  --speculative-hf incoai/Qwen3.8-27B-DFlash2 \
  --prompt "Explain Metal simdgroups:" \
  --max-tokens 128
```

### Configuration

- **Memory & context**: Minimum **16 GiB UMA**. For coding agents, **96K–128K** context with `--kv-format int8` avoids frequent compaction.
- **Concurrency & multi-model residency**: `--concurrency` defaults to `8`; lowering it to `1`–`2` on 16–64 GiB Macs frees per-slot buffers for longer context and larger prefix caches. `--max-loaded-models` defaults to `1` (set `2` or `auto` on high-UMA Macs for co-residency).
- **Automatic NVMe MoE streaming**: Engages automatically when sparse-MoE weights exceed UMA (`GENIE_EXPERT_CACHE_BYTES` pins a smaller pool; `--no-expert-streaming` forces full residency).

#### Recommended Coding-Agent Presets

| Mac UMA | Recommended Checkpoint | Key Per-Model Flags |
| --- | --- | --- |
| **16 GiB** (min) | `mlx-community/Inkling-2-Mini-4bit` + `incoai/Inkling-2-Mini-DFlash2` | `GENIE_EXPERT_CACHE_BYTES=4g --kv-format int8 --context 96k --concurrency 1` |
| **24–32 GiB** | `gpustack/Inkling-2-Mini-MLX-4bit-dynamic` (or `Qwen3.8-27B-4bit` at `96k`, `c=1`) | `--kv-format int8 --context 128k --concurrency 2` |
| **48–64 GiB** | `gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic` (or `Qwen3.8-27B-4bit` / streamed `Hy4-flash`) | `--kv-format int8 --context 128k --concurrency 2` |
| **96–128 GiB** | `mlx-community/Qwen3.8-27B-8bit` + `DFlash2` (or `inferencerlabs/Hy4-flash-MLX-Q4s` at `128k`) | `--kv-format int8 --context 256k --concurrency 4` |
| **192–512 GiB** | `inferencerlabs/Hy4-flash-MLX-Q4s` (full resident) | `--kv-format int8 --context 256k --concurrency 4` |

Pass any preset's flags directly to `genie attach` (or `genie start` for single-model mode), e.g.:

```sh
genie attach --served-model-name qwen4 \
  --model-hf gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic \
  --kv-format int8 --context 128k --concurrency 2 \
  --temperature 0.6 --top-p 0.95 --top-k 20
```

See [docs/serve.md](./docs/serve.md#server-flags) or `genie --help` for all flags and `GENIE_*` environment variables.

### Connect Coding Agents & SDKs

Point your agent at any `--served-model-name` you attached (such as `qwen4` / `inkling2` above, or `genie` when using single-model `genie start --model-hf ...`). Switching model names in your agent wakes the target model on demand.

- **Claude Code (`~/.claude/settings.json`)** *(switch aliases anytime via `/model opus`, `/model sonnet`, or `/model haiku`)*:

  ```json
  {
    "env": {
      "ANTHROPIC_BASE_URL": "http://127.0.0.1:8000",
      "ANTHROPIC_AUTH_TOKEN": "local",
      "ANTHROPIC_MODEL": "qwen4",
      "ANTHROPIC_DEFAULT_OPUS_MODEL": "qwen4",
      "ANTHROPIC_DEFAULT_SONNET_MODEL": "qwen4",
      "ANTHROPIC_DEFAULT_HAIKU_MODEL": "inkling2"
    }
  }
  ```

- **Codex (`~/.codex/config.toml`)** *(switch models anytime with `codex -m inkling2`)*:

  ```toml
  model = "qwen4"
  model_provider = "genie"

  [model_providers.genie]
  name = "Genie"
  base_url = "http://127.0.0.1:8000/v1"
  wire_api = "responses"
  requires_openai_auth = true
  ```

- **Pi (`~/.pi/agent/models.json`)** *(switch between attached models via `/model`)*:

  ```json
  {
    "providers": {
      "genie": {
        "api": "openai-completions",
        "baseUrl": "http://127.0.0.1:8000/v1",
        "apiKey": "local",
        "models": [
          {
            "id": "qwen4",
            "reasoning": true,
            "contextWindow": 131072,
            "promptCache": { "short": 1800 }
          },
          {
            "id": "inkling2",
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
