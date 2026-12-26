<p align="center">
  <img src="./docs/assets/logo.png" width="92" height="92" alt="Genie logo">
</p>

<h1 align="center">Genie</h1>

<p align="center">
  Local AI inference engine for Apple Silicon — shipped as a single self-contained Rust binary with embedded Metal kernels.<br>
  No Python, no external runtimes, and zero configuration required for coding agents, vision, and speech.
</p>

<p align="center">
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-5b4b9e" alt="License: MIT"></a>
  <a href="./docs/serve.md"><img src="https://img.shields.io/badge/Apple_Silicon-macOS_arm64-2e7d9b" alt="Apple Silicon macOS arm64"></a>
  <a href="./docs/README.md"><img src="https://img.shields.io/badge/Docs-Guides_&_Benchmarks-2e7d9b" alt="Documentation"></a>
</p>

> [!NOTE]
> Apple Silicon (`arm64`) macOS only, minimum **16 GiB UMA**. Requires **macOS 14.0+** (Metal 3.1+); **macOS 26.0+** (Metal 4.0) is recommended for Apple10+ TensorOps.

## [Don't Lie with tok/s](https://x.com/theahmadosman/status/2127291450861683018)

<p align="center">
  <a href="./docs/bench.md#dont-lie-with-toks--agentx-long-horizon-coding-replay">
    <img src="./docs/assets/diagrams/bench-agentx.svg" alt="AgentX Long-Horizon Coding Replay">
  </a>
  <br><sub>AgentX long-horizon coding replay (<code>semianalysis_cc_traces_weka_062126</code>, <code>128K</code> context, <code>c = 2</code>, <code>T = 0.6</code>).</sub>
</p>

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
genie start --port 8000                                                  # background LaunchAgent (or `genie serve` in foreground)
genie plan --model-hf gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic            # preview optimal context & UMA fit before downloading
genie attach --served-model-name qwen4 --model-hf gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic
genie attach --served-model-name inkling2 --model-hf gpustack/Inkling-2-Mini-MLX-4bit-dynamic
genie ps -w                                                              # live CPU / GPU / UMA / SSD dashboard
```

One-shot generation and pure-Rust speech transcription (`WAV`, `FLAC`, `MP3`, `M4A`, `OGG` — no `ffmpeg`):

```sh
genie generate --model-hf mlx-community/Qwen3.8-27B-4bit --speculative-hf incoai/Qwen3.8-27B-DFlash2 --prompt "Explain Metal simdgroups:"
genie transcribe --model-hf gpustack/Cohere-Transcribe-2.0-Nano-MLX-4bit-dynamic sample.wav --timestamps word
```

<details>
<summary>Connect Coding Agents (Claude Code, Codex, Pi)</summary>

Point your agent at any attached `--served-model-name` (or `genie` in single-model mode):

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
- **Pi (`~/.pi/agent/models.json`)**:
  ```json
  {
    "providers": {
      "genie": {
        "api": "openai-completions",
        "baseUrl": "http://127.0.0.1:8000/v1",
        "apiKey": "local",
        "models": [{ "id": "qwen4", "reasoning": true, "contextWindow": 131072 }]
      }
    }
  }
  ```

See [docs/serve.md](./docs/serve.md) for full CLI flags, environment variables, and HTTP/Audio/SystemOne APIs.

</details>

## Architecture

<p align="center">
  <img src="./docs/assets/diagrams/architecture.svg" alt="Genie Architecture Overview">
</p>

- **APIs & Agents**: OpenAI Chat/Responses, Anthropic Messages, SystemOne (`POST /v1/systemone`), and OpenAI Audio (`transcriptions` / `alignments`).
- **Runtime & Speculation**: On-demand multi-model wake (`attach` / `detach`), continuous batching, UMA + NVMe radix prefix cache, and multi-lane speculative decoding (DFlash2, DFly2, native MTP, block-diffusion dLLM).
- **Zero-Config UMA Planning**: Automatically solves context, KV/state precision, concurrency, and lazy NVMe MoE expert streaming while reserving `>= 35%` UMA for macOS.
- **Metal Kernels & Weights**: Chip-routed M1–M5 Metal / Metal 4 TensorOps kernels (verified via `make verify`), directly loading MLX (`Q4`–`Q8`, `BF16`), Genie dynamic, and low-bit GGUF (`IQ1`–`Q8_0`) checkpoints with native Metal vision and pure-Rust audio.

## Supported Models

| Model | Type | 4-bit Size | Min / Rec UMA | Modalities & Speculation |
| --- | --- | --- | --- | --- |
| [**NemoChonk-Nano-95B-A7B**](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | 95B/7B Hybrid MoE | ~47–54 GiB | 48 / 64–128 GiB | Text, Vision · Native MTP / DFlash2 |
| [**DeepSeek-V4.1-Flash-1214**](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) | 763B Sparse MoE *(GGUF)* | ~113 GiB (+103 GiB SSD) | 64 / 192 GiB+ | Text, Image (`mmproj`) |
| [**Muse-Glimmer-1.5-30B**](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) | 30B Dense Split-KV | ~16–18 GiB | 36 / 64 GiB+ | Text, Image, Video · DFlash2 |
| [**Qwen4-35B-A3B**](https://huggingface.co/Qwen/Qwen4-35B-A3B) | 35B/3B Hybrid MoE | ~30 GiB (+11 GiB SSD) | 24 / 48–64 GiB+ | Text, Vision · DFlash2 |
| [**Clover-35B-A3B-Preview**](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview) | 35B/3B Block-Diffusion MoE | ~19 GiB | 24 / 32–48 GiB+ | Text · Native Self-Speculative |
| [**Hy4-Flash**](https://huggingface.co/tencent/Hy4-flash) | Sparse LatentMoE + MLA | ~86 GiB (+118 GiB SSD) | 64 / 128–192 GiB | Text, Vision · DFly2 |
| [**Inkling-2-Mini**](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | Looped Sparse MoE | ~15.7 GiB | 16 / 24–32 GiB+ | Text, Vision · DFlash2 |
| [**MiniCPM5-15B-A2.5B**](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) | 15B/2.5B Sparse MoE | ~8.6 GiB | 16 / 24–32 GiB+ | Text |
| [**Qwen3.8-27B**](https://huggingface.co/Qwen/Qwen3.8-27B) | 27B Dense Hybrid GDN | ~19.2 GiB | 32 / 48–64 GiB+ | Text, Vision · DFlash2 |
| [**Clef-2**](https://huggingface.co/Cloudflare/clef-2) / [**Clef-Flash**](https://huggingface.co/Cloudflare/clef-flash) | Decision Models | ~31 / 7.0 GiB | 24 / 16 GiB min | Text, Vision (`POST /v1/systemone`) |
| [**Cohere Transcribe 2.0**](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) / [**Nano**](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) | 2B / 450M ASR | 1.24 GiB / 362 MiB | 16 GiB | Speech ASR & Word Alignment |

Ready-to-run dynamic checkpoints (with bundled drafters) live in the [`gpustack/genie` Hugging Face collection](https://huggingface.co/collections/gpustack/genie). Standard `mlx-community` group-64 checkpoints work directly; run `genie plan --model-hf <repo>` to check fit on your Mac.

## Documentation & License

- [Serving, CLI & HTTP APIs](./docs/serve.md) · [Benchmarking & Fairness](./docs/bench.md) · [Model Conversion](./docs/convert.md) · [Docs Index](./docs/README.md)
- Licensed under the [MIT License](./LICENSE).
