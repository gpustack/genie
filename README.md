# Genie

[![License](https://img.shields.io/badge/License-MIT-5b4b9e)](./LICENSE)
[![Platform](https://img.shields.io/badge/Apple_Silicon-macOS_arm64-2e7d9b)](./docs/serve.md)
[![Documentation](https://img.shields.io/badge/Docs-Guides_&_Benchmarks-2e7d9b)](./docs/README.md)

<img src="./docs/assets/logo.png" width="100" height="100" alt="Genie logo">

Genie is a local LLM inference engine built for Apple Silicon. It ships as a single self-contained binary with embedded Metal kernel libraries—no external runtime dependencies and zero configuration required for local models and coding agents.

See the [Serving Guide](./docs/serve.md), [Benchmarking Guide](./docs/bench.md), and [Documentation Index](./docs/README.md) for full details.

## Architecture

![Genie Architecture Overview](./docs/assets/diagrams/architecture.svg)

- **Clients & Agents**: OpenAI Chat/Responses, Anthropic Messages (Claude Code / Codex / Pi), SystemOne / Jev / Clef (`POST /v1/systemone`), OpenAI Audio (`POST /v1/audio/transcriptions` and `POST /v1/audio/alignments`), and local CLI for text, vision, and speech.
- **Genie Runtime**: On-demand multi-model wake (`attach` / `detach` over local UDS) with first-class `generation`, `decision`, and `transcription` model separation, continuous batching (`--concurrency 8`), LPM scheduling, multi-lane DFlash2 / DFly2 & native block-diffusion (dLLM) self-speculative decoding, pure-Rust multi-format audio decoding (`ffmpeg`-free), UMA-aware NVMe MoE & Engram streaming, native Metal vision towers, and a zero-copy UMA + NVMe radix prefix cache.
- **Apple AI Suite & MLX / GGUF Weights**: Chip-routed Metal kernels across M1–M5 (Metal 4 TensorOps on Apple10+, optional Core ML ANE prefill on Apple9), directly loading MLX-compatible (`Q4` / `Q5` / `Q6` / `Q8` / `BF16`) weights and zero-copy low-bit GGUF (`IQ1` / `IQ2` / `IQ4_NL` / `Q5_K` / `Q8_0`) checkpoints.
- **Apple Silicon Base**: Runs natively on MacBook Pro, Mac mini, Mac Studio, and Mac Pro Unified Memory (UMA) and local NVMe SSD.

## Highlights

- **On-demand multi-model serving**: Boot empty with `0 B` GPU memory, `genie attach` multiple checkpoints with per-model flags, and let Genie wake, queue, and serialize Metal switches automatically by request `model` name.
- **Zero-config Apple Silicon tuning & `genie plan`**: Preview optimal settings and the achievable context matrix for any local or remote Hugging Face model without downloading weights (`genie plan --model-hf <repo>`). When flags are omitted, `serve` / `start` / `attach` automatically solve `--context`, `--kv-format`, `--activation-format`, `--cached-state-format`, `--concurrency`, and MoE NVMe expert streaming while reserving `>= 35%` of UMA for macOS and desktop apps.
- **Native Metal 4 & multi-lane speculation**: Chip-routed M1–M5 kernels (Metal 4 `BF16` / `W4A8` TensorOps, absorbed MLA & DSA sparse attention, grouped MoE GEMV/GEMM) paired with Roofline-scaled DFlash2 / DFly2 and block-diffusion (dLLM) self-speculative verification at lossless greedy parity.
- **Direct MLX, dynamic & low-bit GGUF support**: Serves `mlx-community` affine group-64 checkpoints (`Q4G64`–`Q8G64`, `BF16`), Genie dynamic checkpoints ([`tools/convert/`](./tools/convert/)), and sharded low-bit GGUF checkpoints (`IQ1` / `IQ2` MoE + NVMe `IQ4_NL` Engram, `Q5_K` / `Q8_0` dense) directly without offline conversion.
- **Hardware-verified kernels**: Explicit, wildcard-free dispatch tables (`crates/metal/src/nn/linear_dispatch.rs`) verified on Apple Silicon via `make verify` against CPU references and negative controls.

## Supported Models & Hardware Requirements

Requires Apple Silicon (`arm64`) on **macOS 14.0+ (Sonoma, Metal 3.1+)**; **macOS 26.0+ (Tahoe, Metal 4.0)** is strongly recommended for Metal 4 TensorOps on Apple10+ (M5 / M5 Max) and driver stability.

| Model | Upstream Weights | Architecture | 4-bit Size (+Drafter) | Min / Recommended UMA | Min Free Disk | Modalities | Speculative |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **NemoChonk-Nano-95B-A7B-Preview** | [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | Hybrid GDP + Sparse NoPE MQA + Wide Residual + Shortcut LatentMoE (OCP `MXFP4` / `Q3G64`) + Pixtral ViT (`mistral_large5`, 95.2B total / 6.7B active, 40L = 32 GDP + 8 DSA-MQA, E=512 top-10, 1M native context (256K default planning target)) | `46.6 GiB` (`oQ3e-mtp`), `53.7 GiB` (`4bit-dynamic`), `54.5 GiB` (`5bit-dynamic` / `oQ4e-mtp`), `57.2 GiB` (`8bit-dynamic`) (+`2.65 GiB` BF16 DFlash2) | 48 GiB (NVMe streamed) / 64–128 GiB+ | ~65 GiB | Text + Vision | Native 3-token MoE-MTP (default) / DFlash2 |
| **DeepSeek-V4.1-Flash-1214** *(low-bit GGUF only)* | [`ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) | Sparse MoE + SWA-128 / Shared Compressed KV + Two-Level DSA + Sinkhorn-20 mHC + Engram (`deepseek41`, 763B total, 40L, E=384 top-6 + 1 shared; low-bit GGUF `IQ1_M` / `IQ2_XXS` only) | ~113 GiB (`IQ1_M`, 5.74 GiB dense + 107 GiB MoE) / ~129 GiB (`IQ2_XXS`) + 103 GiB `IQ4_NL` Engram on SSD (+ optional 927 MiB `BF16` / 494 MiB `Q8_0` `mmproj`) | 64 GiB (NVMe streamed, ~38 GiB peak) / 192 GiB+ (full zero-copy) | ~235 GiB | Text + Image *(optional `deepseek41v` `mmproj` GGUF, static images; `--mmproj` / `--no-vision`)* | — |
| **Muse-Glimmer-1.5-30B** | [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) | Dense Split-KV (`39` SWA-2048 + `13` Global NoPE) + `50L` ViT-G/14 (`muse_glimmer`, 1M+ context) | ~16–18 GiB text (+3.6 GiB BF16 ViT, +5.16 GiB BF16 DFlash2) | 36 GiB (text-only) / 64 GiB+ | ~35–45 GiB | Text + Image + MP4/MOV Video (`video_url`) | DFlash2 |
| **Clef-2** *(decision)* | [`Cloudflare/clef-2`](https://huggingface.co/Cloudflare/clef-2) | Hybrid GDN + Block-Sparse QSA + mHC + PLE MoE + `JointSchemaHead` (`qwen4_moe` + `joint_schema`, 35B total / 3B active) | ~31 GiB (`4bit-dynamic`), ~38 GiB (`5bit-dynamic`), ~57 GiB (`8bit-dynamic`, incl. 218 MiB BF16 head) | 24 GiB (NVMe streamed) / 48–64 GiB+ | ~45 GiB | Text + Vision (`POST /v1/systemone`) | N/A (single-pass) |
| **Qwen4-35B-A3B** | [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) | Hybrid GDN + Block-Sparse QSA + mHC + PLE MoE (`qwen4_moe`) | ~30 GiB (+10.7 GiB PLE on SSD, +0.75 GiB DFlash2) | 24 GiB (NVMe streamed) / 48–64 GiB+ | ~45 GiB | Text + Vision | DFlash2 |
| **MiniCPM5-15B-A2.5B** | [`openbmb/MiniCPM5-15B-A2.5B`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) | Sparse MoE (`minicpm5_moe`) | ~8.6 GiB | 16 GiB (NVMe streamed) / 24–32 GiB+ | ~15 GiB | Text | — |
| **Inkling-2-Mini** | [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | Looped Sparse MoE (`inkling2_loop`) | ~15.7 GiB | 16 GiB (NVMe streamed) / 24–32 GiB+ | ~25 GiB | Text + Vision | DFlash2 |
| **Hy4-Flash** | [`tencent/Hy4-flash`](https://huggingface.co/tencent/Hy4-flash) | Sparse LatentMoE + MLA/DSA + Engram (`hy_v4_flash`) | ~86 GiB (+118 GiB Engram on SSD) | 64 GiB (NVMe streamed) / 128–192 GiB | ~220 GiB | Text + Vision | DFly2 |
| **Clover-35B-A3B-Preview** *(dLLM)* | [`Diffuspace/Clover-35B-A3B-Preview`](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview) | Block-Diffusion Hybrid BD-GDN + Full GQA Sparse MoE (`clover_moe`, 35B total / 3B active, 40L = 30 BD-GDN + 10 Full GQA, E=256 top-8 + 1 shared expert, 128K native context) | ~19 GiB (`4bit-dynamic`), ~23 GiB (`5bit-dynamic`), ~35 GiB (`8bit-dynamic`) | 24 GiB (NVMe streamed) / 32–48 GiB+ (64 GiB+ for `5bit-dynamic` & long context) | ~25–40 GiB | Text | Self-Speculative (native, no external drafter) |
| **Clef-Flash** *(decision)* | [`Cloudflare/clef-flash`](https://huggingface.co/Cloudflare/clef-flash) | Hybrid GDN + Full Attn + `JointSchemaHead` (`qwen3_5` + `joint_schema`) | ~7.0 GiB (4-bit) / ~7.8 GiB (5-bit, incl. 232 MiB BF16 head) | 16 GiB / 24–32 GiB+ | ~12 GiB | Text + Vision (`POST /v1/systemone`) | N/A (single-pass) |
| **Qwen3.8-27B** | [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) | Dense Hybrid GDN + Full Attn (`qwen3_5`) | ~19.2 GiB | 32 GiB / 48–64 GiB+ | ~30 GiB | Text + Vision | DFlash2 |
| **Cohere Transcribe 2.0** *(transcription)* | [`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) | FastConformer Encoder-Decoder (`cohere_asr_v2`, 2B: 48L enc / 8L dec, `10ms`/`80ms` alignment heads) | `1.24 GiB` (`4bit-dynamic`), `1.51 GiB` (`5bit-dynamic`), `2.18 GiB` (`8bit-dynamic`) | 16 GiB / 16 GiB+ | ~3–5 GiB | Audio ASR + Forced Alignment (`POST /v1/audio/{transcriptions,alignments}`) | N/A (offline chunked) |
| **Cohere Transcribe 2.0 Nano** *(transcription)* | [`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) | FastConformer Encoder-Decoder (`cohere_asr_v2`, 450M: 24L enc / 4L dec, `10ms`/`80ms` alignment heads) | `362 MiB` (`4bit-dynamic`), `402 MiB` (`5bit-dynamic`), `540 MiB` (`8bit-dynamic`) | 16 GiB / 16 GiB+ | ~1–2 GiB | Audio ASR + Forced Alignment (`POST /v1/audio/{transcriptions,alignments}`) | N/A (offline chunked) |

> Ready-to-run dynamic checkpoints (including bundled `speculator/` weights and `gpustack/Cohere-Transcribe-2.0[-Nano]-MLX-{4,5,8}bit-dynamic` ASR checkpoints) are hosted in the [`gpustack/genie` Hugging Face collection](https://huggingface.co/collections/gpustack/genie). Standard `mlx-community` group-64 checkpoints also work directly; see [Checkpoint Selection](./docs/bench.md#checkpoint-selection) for precision trade-offs.

## [Don't Lie with tok/s](https://x.com/theahmadosman/status/2127291450861683018)

Real-World AgentX Coding Replay (`semianalysis_cc_traces_weka_062126`, `128K` context, `c = 2`, `T = 0.6`).

[![Don't Lie with tok/s — AgentX Long-Horizon Coding Replay](./docs/assets/diagrams/bench-agentx.svg)](./docs/bench.md#dont-lie-with-toks--agentx-long-horizon-coding-replay)

See [docs/bench.md](./docs/bench.md#benchmark-results) for per-model text, prefix-cache, speculative, and vision benchmarks (including [NemoChonk-Nano-95B-A7B-Preview](./docs/assets/diagrams/bench-nemochonk-nano-95b.svg) and [Muse-Glimmer-1.5-30B](./docs/assets/diagrams/bench-muse-glimmer-1.5-30b.svg)) and reproduction scripts.

Independent end-to-end coding and extraction evaluations of Genie on Apple Silicon (using [`darkmux`](https://github.com/kstrat2001/darkmux) across sandboxed real-world tasks) are published on the [darkmux Apple M5 Max leaderboard](https://evals.darkmux.com/machines/apple-m5-max).

## Quick Start

### Install

Requires an Apple Silicon Mac (macOS 14.0+ compatible, macOS 26.0+ recommended) and Node.js 18+:

```sh
npm install -g @gpustack/genie
# or: pnpm add -g @gpustack/genie
```

### Start or Serve & Multi-Model Wake

Both `genie start` (background macOS LaunchAgent, auto-starts on login) and `genie serve` (foreground process) bind `0.0.0.0:8000` by default and support empty boot with on-demand multi-model wake via `genie attach` / `genie detach`:

```sh
# 1. Start empty in the background (or run `genie serve --port 8000` in the foreground):
genie start --port 8000

# 2. (Optional) Preview recommended config & max context before downloading weights:
genie plan --model-hf gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic

# 3. Attach models for on-demand wake (auto-tuned for your Mac's UMA; add --preload to load now):
genie attach --served-model-name qwen4 --model-hf gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic
genie attach --served-model-name inkling2 --model-hf gpustack/Inkling-2-Mini-MLX-4bit-dynamic

# Or launch a single checkpoint directly (served under model name "genie"):
# genie serve --model-hf gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic
# genie serve --model /path/to/checkpoint

genie ps -w                              # live CPU/GPU/UMA/SSD dashboard + attached models
genie ps --args                          # print copy-pasteable `genie attach ... --replace` commands
genie logs -f                            # stream logs and download progress
genie model ls                           # list cached models (`genie model rm <name>` / `--all`)
genie cache ls                           # list SSD prefix caches (`genie cache rm <id>` / `--all`)
genie detach --served-model-name inkling2 # unload & detach one model (or `genie detach --all`)
genie stop                               # stop the background service

# Enable Zsh or Bash tab completion (also auto-installed by `genie start`):
genie completion install
```

### Generate

Run a one-shot prompt and exit without keeping weights resident:

```sh
genie generate \
  --model-hf mlx-community/Qwen3.8-27B-4bit \
  --speculative-hf incoai/Qwen3.8-27B-DFlash2 \
  --prompt "Explain Metal simdgroups:" \
  --max-tokens 128
```

### Transcribe & Forced Alignment

Run offline speech-to-text transcription or encoder-only forced alignment (`WAV`, `FLAC`, `MP3`, `M4A/AAC-LC`, `OGG` Vorbis & Opus — pure Rust, no `ffmpeg` required):

```sh
genie transcribe \
  --model-hf gpustack/Cohere-Transcribe-2.0-Nano-MLX-4bit-dynamic \
  sample.wav \
  --timestamps word

genie transcribe \
  --model-hf gpustack/Cohere-Transcribe-2.0-MLX-4bit-dynamic \
  sample.wav \
  --align "reference transcript"
```

When serving via `genie serve` / `genie start` / `genie attach`, ASR checkpoints expose `POST /v1/audio/transcriptions` and `POST /v1/audio/alignments`. See [docs/serve.md](./docs/serve.md#post-v1audiotranscriptions-openai-audio-transcription-api) for all fields and formats.

### Configuration

- **Automatic UMA-aware planning (`genie plan`)**: Minimum **16 GiB UMA**. When `--context`, `--kv-format`, `--activation-format`, `--cached-state-format`, or `--concurrency` are omitted on `start` / `serve` / `attach`, Genie automatically solves them for your Mac while reserving `>= 35%` of total UMA for macOS and desktop apps—preferring `bf16` KV at up to `256K` context when headroom permits, and stepping down concurrency or KV/state precision (`int8`) when UMA is tight. Run `genie plan --model-hf <repo>` to preview the recommended config and `BF16` vs `INT8` max context matrix before downloading weights.
- **Multi-model residency & idle sleep**: `--max-loaded-models` defaults to `1` (set `2` or `auto` on high-UMA Macs for co-residency; default-lazy MoE expert pools automatically cap to `min(B_safe, B_anon_ceil) / N_eff` so co-resident models stay loaded without eviction cascades). Idle loaded models sleep after `--idle-timeout` (default `10m`, or `off`) and wake on demand.
- **Context-First Default-Lazy MoE streaming**: Across all six sparse MoE architectures (`inkling2_loop`, `hy_v4_flash`, `clover_moe`, `qwen4_moe` / `Clef-2`, `minicpm5_moe`, and `deepseek41`), Genie sizes context and KV precision first and allocates demand-paged NVMe expert pools elastically from remaining headroom (`0` cold expert reads at `open()`). When headroom covers all routed experts, Identity-Slot Mode promotes each layer in-place to the zero-indirection `FullResident` fast path once populated (and `deepseek41` GGUF stays directly on zero-copy `MAP_PRIVATE` shards when the full backbone fits). Use `--no-expert-streaming` (`GENIE_NO_EXPERT_STREAMING=1`) as the sole opt-out for eager full residency, `GENIE_EXPERT_CACHE_BYTES` to pin an explicit pool cap, or `GENIE_MOE_PREFILL_LOOKAHEAD=0` as a diagnostic toggle to disable `L -> L+1` prefill lookahead prefetch (see [docs/serve.md](./docs/serve.md#environment-variables)).

#### Recommended Checkpoints by Mac UMA

| Mac UMA | Recommended Checkpoint | Notes |
| --- | --- | --- |
| **16 GiB** (min) | `mlx-community/Inkling-2-Mini-4bit` + `incoai/Inkling-2-Mini-DFlash2` | Auto-plans NVMe expert streaming + `int8` KV (`GENIE_EXPERT_CACHE_BYTES=4g` optional) |
| **24–32 GiB** | `gpustack/Clover-35B-A3B-Preview-MLX-4bit-dynamic`, `gpustack/Inkling-2-Mini-MLX-4bit-dynamic`, or `Qwen3.8-27B-4bit` | Auto-steps down KV/concurrency to maximize coding context; `Clover` includes native self-speculative decoding |
| **48–64 GiB** | `gpustack/Muse-Glimmer-1.5-30B-MLX-4bit-dynamic`, `gpustack/Clover-35B-A3B-Preview-MLX-4bit-dynamic` (`5bit-dynamic` on 64 GiB+), `gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic`, `Qwen3.8-27B-Coder390-MLX-5bit-dynamic`, or local `DeepSeek-V4.1-Flash-1214` `IQ1_M` GGUF *(64 GiB, NVMe streamed)* | `Muse-Glimmer` supports 1M+ split KV, ViT-G/14 image/video & DFlash2; `Clover` needs zero external drafter; `Qwen4` fits `256K` in `bf16` with `>= 26 GiB` OS headroom; `DeepSeek-V4.1-Flash-1214` low-bit GGUF streams via `MoeSlotPool` (`~38 GiB` peak) |
| **96–128 GiB** | `mlx-community/Qwen3.8-27B-8bit` + `DFlash2` or `inferencerlabs/Hy4-flash-MLX-Q4s` | Full `256K` headroom and streamed `Hy4-flash` |
| **192–512 GiB** | `inferencerlabs/Hy4-flash-MLX-Q4s` or local `DeepSeek-V4.1-Flash-1214` `IQ1_M` GGUF *(low-bit GGUF only, full zero-copy)* | Full resident `Hy4-flash` / `DeepSeek-V4.1-Flash-1214` + high concurrency / co-residency |

Any explicitly passed CLI flag or `GENIE_*` environment variable overrides the planner, e.g.:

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
