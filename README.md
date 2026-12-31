# Genie

[![License](https://img.shields.io/badge/License-MIT-5b4b9e)](./LICENSE)
[![Platform](https://img.shields.io/badge/Apple_Silicon-macOS_arm64-2e7d9b)](./docs/serve.md)
[![Documentation](https://img.shields.io/badge/Docs-Guides_&_Benchmarks-2e7d9b)](./docs/README.md)

<img src="./docs/assets/logo.png" width="96" height="96" alt="Genie logo">

Local AI inference engine for Apple Silicon — shipped as a single self-contained Rust binary with embedded Metal kernels. No Python, no external runtimes, and zero configuration required for coding agents, vision, and speech.

> [!NOTE]
> Apple Silicon (`arm64`) macOS only, minimum **16 GiB UMA**. Requires **macOS 14.0+** (Metal 3.1+); **macOS 26.0+** (Metal 4.0) is recommended for Apple10+ TensorOps.

## [Don't Lie with tok/s](https://x.com/theahmadosman/status/2127291450861683018)

[![AgentX Long-Horizon Coding Replay](./docs/assets/diagrams/bench-agentx.svg)](./docs/bench.md#dont-lie-with-toks--agentx-long-horizon-coding-replay)

*AgentX long-horizon coding replay (`semianalysis_cc_traces_weka_062126`, `128K` context, `c = 2`, `T = 0.6`).*

Genie's cross-engine benchmark suite ([`tools/bench/`](./tools/bench/)) enforces strict fairness guardrails so numbers cannot be inflated by warm caches, thermal skew, or mismatched precision:

- **Cold & thermally isolated**: salted prompts with prefix caching off for cold TTFT/prefill, and a 30 s thermal cooldown between arms.
- **Matched weights & native GPU**: MLX engines share identical checkpoints and `BF16` drafters; every competitor runs its native Metal GPU path.
- **Explicit alignment & parity**: bare names are factory defaults, overrides are explicitly labeled, greedy arms check lossless parity, and `ignore_eos` semantics are disclosed.

Full methodology, per-model results, and reproduction scripts live in [docs/bench.md](./docs/bench.md#benchmark-results). Independent end-to-end Apple M5 Max coding evaluations are published on the [darkmux leaderboard](https://evals.darkmux.com/machines/apple-m5-max).

## Quick Start

### Install

Requires Apple Silicon macOS and Node.js 18+:

```sh
npm install -g @gpustack/genie
# or: pnpm add -g @gpustack/genie
```

### Serve & Multi-Model Wake

Boot empty with `0 B` GPU memory and attach models for on-demand wake (or run `genie serve --model-hf <repo>` directly):

```sh
# Start empty in the background (or run `genie serve` in the foreground)
genie start --port 8000

# Preview optimal context & UMA fit before downloading
genie plan --model-hf gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic

# Attach models for on-demand wake (SafeTensors/MLX or GGUF with optional :variant)
genie attach --served-model-name qwen4 --model-hf gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic
genie attach --served-model-name inkling2 --model-hf gpustack/Inkling-2-Mini-MLX-4bit-dynamic
genie attach --served-model-name qwen38-gguf --model-hf ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_XXS

# Watch live CPU / GPU / UMA / SSD status
genie ps -w
```

One-shot generation and pure-Rust speech transcription (`WAV`, `FLAC`, `MP3`, `M4A`, `OGG` — no `ffmpeg`):

```sh
genie generate --model-hf mlx-community/Qwen3.8-27B-4bit --speculative-hf incoai/Qwen3.8-27B-DFlash2 --prompt "Explain Metal simdgroups:"
genie transcribe --model-hf gpustack/Cohere-Transcribe-2.0-Nano-MLX-4bit-dynamic sample.wav --timestamps word
```

<details>
<summary>Connect Coding Agents (Claude Code, Codex, Pi, Kimi Code, Qwen)</summary>

Sync coding-agent configs automatically on `attach` / `detach` (preserving existing providers, comments, and secrets), or configure them manually:

```sh
# Sync automatically on attach (targets: pi, codex, claude-code, kimi-code, qwen, all)
genie attach --served-model-name qwen4 --model-hf gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic --agent pi,codex,claude-code,kimi-code,qwen
# Decision classifiers sync to pi only (other agents are skipped under --agent all)
genie attach --served-model-name clef-flash --model-hf gpustack/Clef-Flash-MLX-4bit-dynamic --agent all
genie detach qwen4 --agent all
```

- **Claude Code (`~/.claude/settings.json`)**:
  ```json
  {
    "env": {
      "ANTHROPIC_BASE_URL": "http://127.0.0.1:8000",
      "ANTHROPIC_AUTH_TOKEN": "local",
      "ANTHROPIC_MODEL": "qwen4"
    }
  }
  ```
- **Codex (`~/.codex/config.toml`)**:
  ```toml
  model = "qwen4"
  model_provider = "genie"

  [model_providers.genie]
  name = "Genie"
  base_url = "http://127.0.0.1:8000/v1"
  wire_api = "responses"
  requires_openai_auth = true
  ```
- **Pi (`~/.pi/agent/models.json`)** — supports both generation models and SystemOne `Decision` classifiers:
  ```json
  {
    "providers": {
      "genie": {
        "api": "openai-completions",
        "baseUrl": "http://127.0.0.1:8000/v1",
        "apiKey": "local",
        "models": [
          { "id": "qwen4", "name": "[Genie] qwen4", "reasoning": true, "input": ["text", "image"], "contextWindow": 262144, "maxTokens": 128000 },
          { "type": "classifier", "id": "clef-flash", "name": "[Genie] clef-flash", "api": "typesafe-system-one", "input": ["text", "image"], "contextWindow": 65536, "compat": { "imageInput": "images", "sendImageOptInHeader": false } }
        ]
      }
    }
  }
  ```
- **Kimi Code (`~/.kimi-code/config.toml`)**:
  ```toml
  [providers.genie]
  type = "openai"
  base_url = "http://127.0.0.1:8000/v1"
  api_key = "local"

  [models."genie/qwen4"]
  provider = "genie"
  model = "qwen4"
  display_name = "[Genie] qwen4"
  max_context_size = 262144
  max_output_size = 128000
  default_effort = "max"
  capabilities = ["thinking", "always_thinking", "image_in", "tool_use", "dynamically_loaded_tools"]
  support_efforts = []
  ```
- **Qwen (`~/.qwen/settings.json`)**:
  ```json
  {
    "env": { "GENIE_API_KEY": "local" },
    "modelProviders": {
      "openai": [
        {
          "id": "qwen4",
          "name": "[Genie] qwen4",
          "baseUrl": "http://127.0.0.1:8000/v1",
          "envKey": "GENIE_API_KEY",
          "generationConfig": {
            "modalities": { "image": true },
            "extra_body": { "enable_thinking": true, "reasoning_effort": "max" },
            "samplingParams": { "temperature": 1, "top_p": 0.9 },
            "contextWindowSize": 262144
          }
        }
      ]
    }
  }
  ```

See [docs/models.md](./docs/models.md) to pick models by Apple Silicon UMA tier (`16`–`192+ GiB`), and [docs/serve.md](./docs/serve.md) for full CLI flags, environment variables, and HTTP/Audio/SystemOne APIs.

</details>

## Architecture

![Genie Architecture Overview](./docs/assets/diagrams/architecture.svg)

- **APIs & Agents**: OpenAI Chat/Responses, Anthropic Messages, SystemOne (`POST /v1/systemone`), and OpenAI Audio (`transcriptions` / `alignments`).
- **Runtime & Speculation**: On-demand multi-model wake (`attach` / `detach`), continuous batching, UMA + NVMe radix prefix cache, and multi-lane speculative decoding (DFlash2, DFly2, native MTP, block-diffusion dLLM).
- **Zero-Config UMA Planning**: Automatically solves context, KV/state precision, concurrency, and lazy NVMe MoE expert streaming while reserving `>= 35%` UMA for macOS.
- **Metal Kernels & Weights**: Chip-routed M1–M5 Metal / Metal 4 TensorOps kernels (verified via `make verify`), directly loading MLX (`Q4`–`Q8`, `BF16`), Genie dynamic, and low-bit GGUF (`IQ1`–`Q8_0`) checkpoints with native Metal vision and pure-Rust audio.

## Supported Models

### Language & Multimodal (LLM / VLM)

Served on `/v1/chat/completions`, `/v1/responses`, and `/v1/messages`:

| Model | Type | Checkpoints | 4-bit Size | Min / Rec UMA | Best For & Modalities / Speculation |
| --- | --- | --- | --- | --- | --- |
| [**DeepSeek-V4.1-Flash-1214**](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | 763B Sparse MoE *(GGUF)* | [GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) | ~113 GiB (+103 GiB SSD) | 64 / 192 GiB+ | Heavyweight frontier reasoning & DSML tool use · Text, Image (`mmproj`) · DSpark |
| [**Hy4.1-Flash**](https://huggingface.co/ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF) / [**Hy4-Flash**](https://huggingface.co/tencent/Hy4-flash) | Sparse LatentMoE + MLA | [GGUF](https://huggingface.co/ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF) | ~41–50 GiB (`GGUF`) / ~86 GiB (`MLX`) (+118 GiB SSD) | 64 (`GGUF`) / 128–192 GiB | Long-context math, coding & Chinese/knowledge · Text, Vision · DFly2.1 / DFly2 |
| [**Qwen3.8-Flash-Next**](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) | Hybrid MoE *(GGUF)* | [Coder GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF) · [GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) | ~28–51 GiB (+27 GiB SSD) | 48 (Coder IQ1_M / IQ2_XS) / 96–192 GiB+ | High-capacity coding & hybrid GDN agent loops · Text, Image (`mmproj`) |
| [**NemoChonk-Nano-95B-A7B**](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | 95B/7B Hybrid MoE | [4bit](https://huggingface.co/gpustack/NemoChonk-Nano-95B-A7B-Preview-MLX-4bit-dynamic) / [5bit](https://huggingface.co/gpustack/NemoChonk-Nano-95B-A7B-Preview-MLX-5bit-dynamic) / [8bit](https://huggingface.co/gpustack/NemoChonk-Nano-95B-A7B-Preview-MLX-8bit-dynamic) · [GGUF](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) | ~53.6 GiB (`MLX`) / ~32–37 GiB (`GGUF`) | 48 / 64–128 GiB | Frontier reasoning & long-horizon coding (`1M` ctx) · Text, Vision (`pixtral`) · Native MTP / DFlash2 |
| [**Qwen3.8-27B**](https://huggingface.co/Qwen/Qwen3.8-27B) | 27B Dense Hybrid GDN | [4bit](https://huggingface.co/mlx-community/Qwen3.8-27B-4bit) | ~19.2 GiB | 32 / 48–64 GiB+ | Dense reasoning, ANE prefill & `HqK4V3` long context · Text, Vision · DFlash2 |
| [**Qwen3.8-27B-Coder390**](https://huggingface.co/gpustack/Qwen3.8-27B-Coder390-MLX-4bit-dynamic) | 27B Dense Hybrid GDN | [4bit](https://huggingface.co/gpustack/Qwen3.8-27B-Coder390-MLX-4bit-dynamic) / [5bit](https://huggingface.co/gpustack/Qwen3.8-27B-Coder390-MLX-5bit-dynamic) / [8bit](https://huggingface.co/gpustack/Qwen3.8-27B-Coder390-MLX-8bit-dynamic) | ~19.2 GiB | 32 / 48–64 GiB+ | Efficient-thinking coding & software engineering · Text, Vision · Bundled DFlash2-FP8 |
| [**DaisyRose-27B**](https://huggingface.co/RadixArk/DaisyRose-27B) | 27B Dense Hybrid GDN | [4bit](https://huggingface.co/gpustack/DaisyRose-27B-MLX-4bit-dynamic) / [5bit](https://huggingface.co/gpustack/DaisyRose-27B-MLX-5bit-dynamic) / [8bit](https://huggingface.co/gpustack/DaisyRose-27B-MLX-8bit-dynamic) | ~19.2 GiB | 32 / 48–64 GiB+ | Agentic multi-turn tool use & task execution · Text, Vision · Native 1-layer MTP |
| [**Qwen4-35B-A3B**](https://huggingface.co/Qwen/Qwen4-35B-A3B) | 35B/3B Hybrid MoE | [4bit](https://huggingface.co/gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic) / [5bit](https://huggingface.co/gpustack/Qwen4-35B-A3B-MLX-5bit-dynamic) / [8bit](https://huggingface.co/gpustack/Qwen4-35B-A3B-MLX-8bit-dynamic) · [GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) | ~20–30 GiB (`MLX`) / ~14–15.5 GiB (`GGUF` + SSD PLE) | 24 / 48–64 GiB+ | Balanced daily coding & tool calling (`262K` ctx) · Text, Vision · DFlash2 |
| [**Swift-Qwen4-35B-A3B**](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) | 35B/3B Hybrid MoE | [4bit](https://huggingface.co/gpustack/Swift-Qwen4-35B-A3B-MLX-4bit-dynamic) / [5bit](https://huggingface.co/gpustack/Swift-Qwen4-35B-A3B-MLX-5bit-dynamic) / [8bit](https://huggingface.co/gpustack/Swift-Qwen4-35B-A3B-MLX-8bit-dynamic) · [GGUF](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF) | ~20.2 GiB (`MLX`) / ~14.0 GiB (`GGUF` + SSD PLE) | 24 / 48–64 GiB+ | Concise thinking (`-54%` thinking tokens) & stronger terminal/agentic coding · Text, Vision · DFlash2 |
| [**Cyber-Frost-35B**](https://huggingface.co/Blackfrost-AI/Cyber-Frost-35B) | 35B/3B Hybrid MoE | [4bit](https://huggingface.co/gpustack/Cyber-Frost-35B-MLX-4bit-dynamic) / [5bit](https://huggingface.co/gpustack/Cyber-Frost-35B-MLX-5bit-dynamic) / [8bit](https://huggingface.co/gpustack/Cyber-Frost-35B-MLX-8bit-dynamic) | ~20.2 GiB (+11 GiB SSD) | 24 / 48–64 GiB+ | Cybersecurity auditing, vulnerability analysis & security engineering · Text, Vision · DFlash2 |
| [**Muse-Glimmer-1.5-30B**](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) | 30B Dense Split-KV | [4bit](https://huggingface.co/gpustack/Muse-Glimmer-1.5-30B-MLX-4bit-dynamic) / [5bit](https://huggingface.co/gpustack/Muse-Glimmer-1.5-30B-MLX-5bit-dynamic) / [8bit](https://huggingface.co/gpustack/Muse-Glimmer-1.5-30B-MLX-8bit-dynamic) · [GGUF](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) | ~17–18 GiB (`MLX`) / ~11.8–15.3 GiB (`GGUF`) | 24 (`GGUF`) / 32–64 GiB+ | Video + Image + Coding/Math (`1M+` ctx, `HqK4V3` KV) · Text, Image, Video · DFlash2 |
| [**Clover-35B-A3B-Preview**](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview) | 35B/3B Block-Diffusion MoE | [4bit](https://huggingface.co/gpustack/Clover-35B-A3B-Preview-MLX-4bit-dynamic) / [5bit](https://huggingface.co/gpustack/Clover-35B-A3B-Preview-MLX-5bit-dynamic) / [8bit](https://huggingface.co/gpustack/Clover-35B-A3B-Preview-MLX-8bit-dynamic) | ~19 GiB | 24 / 32–48 GiB+ | Fast zero-drafter self-speculative generation (`128K` ctx) · Text · Native Block-Diffusion |
| [**Inkling-2-Mini**](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | Looped Sparse MoE | [4bit](https://huggingface.co/gpustack/Inkling-2-Mini-MLX-4bit-dynamic) / [5bit](https://huggingface.co/gpustack/Inkling-2-Mini-MLX-5bit-dynamic) / [8bit](https://huggingface.co/gpustack/Inkling-2-Mini-MLX-8bit-dynamic) | ~15.7 GiB | 16 / 24–32 GiB+ | Compact `16 GiB+` looped reasoning & light VLM · Text, Vision · DFlash2 |
| [**MiniCPM5-15B-A2.5B**](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) | 15B/2.5B Sparse MoE | [4bit](https://huggingface.co/gpustack/MiniCPM5-15B-A2.5B-MLX-4bit-dynamic) / [5bit](https://huggingface.co/gpustack/MiniCPM5-15B-A2.5B-MLX-5bit-dynamic) / [8bit](https://huggingface.co/gpustack/MiniCPM5-15B-A2.5B-MLX-8bit-dynamic) | ~8.6 GiB | 16 / 24–32 GiB+ | Snappy `16 GiB` daily chat & low-UMA coding · Text |

### Decision Models (SystemOne)

Served on `POST /v1/systemone`:

| Model | Type | Checkpoints | 4-bit Size | Min / Rec UMA | Best For & Capabilities |
| --- | --- | --- | --- | --- | --- |
| [**Clef-2**](https://huggingface.co/Cloudflare/clef-2) | `qwen4_moe` Decision | [4bit](https://huggingface.co/gpustack/Clef-2-MLX-4bit-dynamic) / [5bit](https://huggingface.co/gpustack/Clef-2-MLX-5bit-dynamic) / [8bit](https://huggingface.co/gpustack/Clef-2-MLX-8bit-dynamic) | ~31 GiB | 24 / 32–48 GiB+ | Single-pass calibrated `choice`/`score`/`noul` routing & diff linting (`4-track` prefix cache) · Text, Vision |
| [**Clef-Flash**](https://huggingface.co/Cloudflare/clef-flash) | `qwen3_5` Decision | [4bit](https://huggingface.co/gpustack/Clef-Flash-MLX-4bit-dynamic) / [5bit](https://huggingface.co/gpustack/Clef-Flash-MLX-5bit-dynamic) / [8bit](https://huggingface.co/gpustack/Clef-Flash-MLX-8bit-dynamic) | ~7.0 GiB | 16 GiB min | Fast low-UMA SystemOne decision routing & bulk classification · Text, Vision |

### Speech Recognition (ASR)

Served on `POST /v1/audio/transcriptions` and `POST /v1/audio/alignments` (pure-Rust decoding, zero `ffmpeg`):

| Model | Type | Checkpoints | 4-bit Size | Min / Rec UMA | Best For & Capabilities |
| --- | --- | --- | --- | --- | --- |
| [**Cohere Transcribe 2.0**](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) | 2B ASR | [4bit](https://huggingface.co/gpustack/Cohere-Transcribe-2.0-MLX-4bit-dynamic) / [5bit](https://huggingface.co/gpustack/Cohere-Transcribe-2.0-MLX-5bit-dynamic) / [8bit](https://huggingface.co/gpustack/Cohere-Transcribe-2.0-MLX-8bit-dynamic) | 1.24 GiB | 16 GiB | Local multilingual ASR (`14` langs) & `10ms`/`80ms` forced word alignment (`WAV`/`FLAC`/`MP3`/`M4A`/`OGG`) |
| [**Cohere Transcribe 2.0 Nano**](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) | 450M ASR | [4bit](https://huggingface.co/gpustack/Cohere-Transcribe-2.0-Nano-MLX-4bit-dynamic) / [5bit](https://huggingface.co/gpustack/Cohere-Transcribe-2.0-Nano-MLX-5bit-dynamic) / [8bit](https://huggingface.co/gpustack/Cohere-Transcribe-2.0-Nano-MLX-8bit-dynamic) | 362 MiB | 16 GiB | Ultra-lightweight ASR co-resident alongside any LLM under `--max-loaded-models 2` |

Standard `mlx-community` group-64 and `GSQ-RCO` GGUF checkpoints also work directly; see the [Apple Silicon Model Selection & Execution Guide](./docs/models.md) or run `genie plan --model-hf <repo>` to check fit on your Mac.

## Documentation & License

- [Model Selection (UMA Tiers)](./docs/models.md) · [Serving, CLI & HTTP APIs](./docs/serve.md) · [Benchmarking & Fairness](./docs/bench.md) · [Model Conversion](./docs/convert.md) · [Docs Index](./docs/README.md)
- Licensed under the [MIT License](./LICENSE).
