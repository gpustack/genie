# Apple Silicon Model Selection & Execution Guide

Use this guide to pick the right model, quantization format (`MLX` dynamic vs `GSQ-RCO GGUF`), KV precision, and speculative drafter for your Mac's Unified Memory (UMA), then copy-paste ready-to-run `genie plan`, `genie serve`, and `genie attach` commands.

For server flags, environment variables, prefix-caching mechanics, and HTTP APIs (`/v1/chat/completions`, `/v1/messages`, `/v1/responses`, `/v1/systemone`, `/v1/audio/*`), see [Serving and Generation](serve.md).

> **Headroom rule**: `genie plan`, `genie serve`, `genie start`, and `genie attach` always reserve `>= 35%` of total macOS UMA (`min(working_set, 75% × total_UMA) − max(10% × total_UMA, 2 GiB) − 512 MiB`) for macOS and desktop apps. Unless noted otherwise, `genie` boots empty with `genie start --port 8000` and wakes attached models on demand.

---

## Apple Silicon UMA Tier Quick-Pick Matrix

Recommended configurations per host UMA tier. GPU UMA footprints exclude NVMe-streamed PLE/Engram tables (noted separately in parentheses) and lazy vision projectors (`0 B` UMA during text-only traffic on `NemoChonk`). Run `genie plan --model-hf <repo>` before downloading to preview exact context and concurrency matrices on your machine.

| Host UMA Tier | Workload | Recommended Model & Format | GPU UMA Footprint (+ NVMe Disk) | Recommended Flags | Speculator Pairing |
| --- | --- | --- | --- | --- | --- |
| **16 GiB** | Fast daily chat / light coding | `MiniCPM5-15B-A2.5B` (`openbmb/MiniCPM5-15B-A2.5B-MLX` or `gpustack/MiniCPM5-15B-A2.5B-MLX-5bit-dynamic`) | `~8.6 GiB` | `--kv-format int8 --context 64k --concurrency 1` | — |
| **16 GiB** | Looped reasoning / light VLM | `Inkling-2-Mini` (`gpustack/Inkling-2-Mini-MLX-4bit-dynamic` or `mlx-community/Inkling-2-Mini-4bit`) | `~15.7 GiB` (streamed MoE) | `--kv-format int8 --context 64k --concurrency 1` | Bundled `DFlash2` (skipped if tight; `--no-speculative` if needed) |
| **16 GiB** | Decision / SystemOne & Speech ASR | `Cloudflare/clef-flash` · `CohereLabs` ASR (`gpustack/Cohere-Transcribe-2.0-MLX-4bit-dynamic` / `Nano`) | `~7.0 GiB` (Clef-Flash) · `1.24 GiB` / `362 MiB` (ASR) | `--context 32k` (`clef-flash`) · `genie transcribe` / `serve` | — |
| **24 GiB** | Hybrid GDN + QSA coding MoE | `Swift-Qwen4-35B-A3B` (`ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF:IQ3_XXS`) | `~14.0 GiB` (`~13.1 GiB` text-only; `+38.2 GiB` NVMe BF16 PLE) | `--kv-format int8 --context 64k --concurrency 1` | Hybrid `--speculative-hf RadixArk/Qwen4-35B-A3B-Dflash2` (`--no-vision` frees `~0.86 GiB`) |
| **24 GiB** | Dense 30B coding / math (text-only) | `Muse-Glimmer-1.5-30B` (`ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF:IQ3_XXS`) | `~11.8 GiB` text (`~15.3 GiB` + `mmproj`) | `--no-vision --kv-format int8 --context 64k --concurrency 1` (`hqk4v3` for `128k`) | Hybrid `--speculative-hf meta-models/Muse-Glimmer-1.5-30B-assistant` |
| **24 GiB** | Block-diffusion self-speculative MoE | `Clover-35B-A3B-Preview` (`gpustack/Clover-35B-A3B-Preview-MLX-4bit-dynamic`) | `~19 GiB` (streamed MoE) | `--kv-format int8 --context 64k --concurrency 1` | Native self-speculative (no external drafter) |
| **24 GiB** | Decision / SystemOne (Clef-2) | `Clef-2` (`gpustack/Clef-2-MLX-4bit-dynamic`) | `~31 GiB` (streamed MoE + PLE) | `--kv-format int8 --context 32k --concurrency 1` | — |
| **32–36 GiB** | Multimodal / video / coding 30B | `Muse-Glimmer-1.5-30B` (`gpustack/Muse-Glimmer-1.5-30B-MLX-4bit-dynamic`; `:IQ3_XXS` optional) | `~17–18 GiB` (`MLX`) · `~15.3 GiB` (`IQ3_XXS` + `mmproj`) | `--kv-format int8 --activation-format auto --context 96k --concurrency 2` (`hqk4v3` for `128k+`) | Bundled `DFlash2` (`meta-models/Muse-Glimmer-1.5-30B-assistant`) |
| **32–36 GiB** | Hybrid GDN + QSA coding MoE | `Swift-Qwen4-35B-A3B` (`GSQ-RCO-GGUF:IQ3_XXS` / `:IQ3_S` or `MLX-4bit-dynamic`) | `~14.0–15.5 GiB` (`GGUF` + SSD PLE) · `~20.2 GiB` (`MLX`) | `--kv-format int8 --context 96k --concurrency 2` | `RadixArk/Qwen4-35B-A3B-Dflash2` |
| **32–36 GiB** | Dense hybrid GDN coding | `Qwen3.8-27B` (`mlx-community/Qwen3.8-27B-4bit`) or `Qwen3.5-27B` (`mlx-community/Qwen3.5-27B-4bit`) | `~19.2 GiB` | `--kv-format int8 --context 96k --concurrency 1` | `--speculative-hf incoai/Qwen3.8-27B-DFlash2` |
| **48 GiB** | Frontier LatentMoE (full-resident / streamed) | `NemoChonk-Nano-95B-A7B-Preview` (`ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF:IQ2_S` or `:IQ3_XXS`) | `~31.7–34.5 GiB` (`GGUF`, lazy `3.1 GiB` `mmproj`: `0 B` text) | `--no-vision --kv-format int8 --context 64k --concurrency 1` (`:IQ2_S` fits safest) | Optional `--speculative-hf TensorFold/NemoChonk-Nano-95B-A7B-DFlash2` (helps when streamed) |
| **48 GiB** | Fast 35B MoE + W4A8 | `Swift-Qwen4-35B-A3B` (`gpustack/Swift-Qwen4-35B-A3B-MLX-4bit-dynamic`) or `Clover-35B-A3B-Preview` (`4bit-dynamic`) | `~20.2 GiB` (`+11 GiB` PLE) · `~19 GiB` (`Clover`) | `--kv-format int8 --activation-format auto --context 128k --concurrency 2` | Bundled `DFlash2` (`Swift-Qwen4`) · Native self-spec (`Clover`) |
| **48 GiB** | Coding hybrid MoE (`qwen4exp`) | `Qwen3.8-Flash-Next` (`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF:IQ1_M` or `...-GGUF:IQ2_XS`) | `~28–34 GiB` (`+27 GiB` NVMe PLE) | `--kv-format int8 --context 128k --concurrency 2` | — |
| **64 GiB** | Frontier 95B LatentMoE (full-resident) | `NemoChonk-Nano-95B-A7B-Preview` (`ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF:IQ3_XXS` / `:IQ3_S`, or `MLX-4bit-dynamic` streamed) | `~34.5–37.2 GiB` (`GGUF` auto-promoted full-resident) · `~53.6 GiB` (`MLX-4bit-dynamic` streamed; `0 B` text vision) | `--kv-format int8 --context 128k --concurrency 2` | None needed on full-resident `:IQ3_XXS` (faster plain); native 3-token MTP on `MLX-4bit-dynamic` |
| **64 GiB** | Frontier MLA + Engram + DFly2.1 | `Hy4.1-Flash` (`ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF:IQ2_XXS` or `:IQ2_S`) | `~41.4–50.4 GiB` (`+118 GiB` NVMe BF16 Engram) | `--kv-format int8 --context 64k --concurrency 1` (`:IQ2_XXS` leaves widest KV room) | Bundled `dfly-Hy4.1-flash-BF16.gguf` / `Q8_0` (`DFly2.1`, auto-discovered) |
| **64 GiB** | High-throughput coding / multimodal | `Swift-Qwen4-35B-A3B-MLX-4bit-dynamic` · `Muse-Glimmer-1.5-30B-MLX-4bit-dynamic` (`5bit-dynamic`) | `~20.2 GiB` · `~18–21 GiB` | `--kv-format bf16` (or `int8` for `128k–256k`) `--activation-format auto --concurrency 2` | Bundled `DFlash2` (`Swift-Qwen4`, `Muse-Glimmer`) |
| **64 GiB** | Multi-model co-residency | `Swift-Qwen4-35B-A3B` + `Clef-2` / `Cohere-Transcribe-2.0` | Combined `<= safe UMA` | `--max-loaded-models 2` (or `auto`; optional `GENIE_EXPERT_CACHE_BYTES`) | Per attached model |
| **96–128 GiB** | Frontier 95B MLX / 5-bit coding | `NemoChonk-Nano-95B-A7B-Preview` (`MLX-4bit-dynamic` or `GSQ-RCO-GGUF:IQ3_S`) · `Hy4.1-Flash` (`:IQ2_S`) | `~53.6 GiB` (`MLX`) / `~37.2 GiB` (`IQ3_S`) · `~50.4 GiB` (`Hy4.1`) | `--kv-format int8 --context 256k --concurrency 4` | Bundled `DFlash2` / Native MoE-MTP (`NemoChonk`) · Bundled `DFly2.1` (`Hy4.1`) |
| **96–128 GiB** | Dense / MoE 5-bit–8-bit quality | `Muse-Glimmer-1.5-30B-MLX-5bit-dynamic` · `Swift-Qwen4-35B-A3B-MLX-5bit-dynamic` · `Qwen3.8-Flash-Next` (`:IQ3_S`) | `~21–51 GiB` | `--kv-format bf16 --activation-format auto --context 256k --concurrency 4` | Bundled `DFlash2` |
| **192+ GiB** | Full-resident 763B MoE + 8-bit MLX | `DeepSeek-V4.1-Flash-1214` (`ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF:IQ1_M` / `:IQ2_XXS`) · `Hy4.1-Flash` (`:IQ2_S`) · `NemoChonk` (`MLX-8bit-dynamic`) | `~113 GiB` (`+103 GiB` NVMe Engram) · `~50.4 GiB` · `~96+ GiB` | `--kv-format int8` (or `bf16`) `--context 256k --concurrency 4` | `dspark-*.gguf` (`DeepSeek-V4.1`) · `DFly2.1` (`Hy4.1`) · `DFlash2` (`NemoChonk`) |

---

## MLX `4bit-dynamic` vs GSQ-RCO GGUF Decision Guide

Genie supports both native MLX group-64 dynamic checkpoints and native zero-copy `MAP_PRIVATE` GSQ-RCO GGUF v3 checkpoints through the same GPU prefix cache, SSD Cold Tier, and OpenAI/Anthropic APIs. Choose between them based on your host UMA and Roofline regime:

1. **Pick MLX `4bit-dynamic` / `5bit-dynamic` when the full model already fits comfortably in your Mac's UMA (`FullResident`)**:
   - **Higher throughput on `32–64+ GiB` Macs**: At load time, Genie repacks `Q4G64` / `Q4G32` weights into `512 B` Apple10+ Metal 4 `W4A8` MXU tiles (and `PlanarQ5` / planar `Q6`/`Q8` tiles on higher-bit dynamic layers) and keeps 4-bit PLE resident on `Qwen4`/`Swift-Qwen4`. On `64 GiB` Macs, `MLX 4bit` delivers higher single-stream and concurrent throughput on `Swift-Qwen4-35B-A3B` and `Muse-Glimmer-1.5-30B` than `IQ3_XXS` GGUF.
   - **Apple9+ Neural Engine (ANE) FFN co-prefill**: On eligible dense `Q4G64` checkpoints (`Qwen3.8-27B`, `Qwen3.5-27B`, `Muse-Glimmer-1.5-30B-MLX-4bit-dynamic`), Genie's startup Roofline probe splits large prefill FFNs (`>= 512` rows) across GPU and ANE. GGUF checkpoints run pure GPU.
   - **30B dense sweet spot (`Muse-Glimmer-1.5-30B`)**: Even though Genie fuses low-bit `gate+up+SwiGLU` across `IQ3_XXS`/`IQ2_*`/`IQ1_*`/`Q2_K`/`Q3_K` (bringing single-stream `IQ3_XXS + DFlash2` close to `4bit-dynamic`), `IQ3_XXS + mmproj` (`~15.3 GiB`) saves only `~2 GiB` over `MLX-4bit-dynamic` (`~17–18 GiB`). Prefer `MLX-4bit-dynamic` on `32 GiB+` Macs for higher quality, multi-lane concurrency, and prefill speed; use `IQ3_XXS` (`--no-vision`, `~11.8 GiB`) primarily on `24 GiB` Macs.
   - **Bundled SafeTensors `DFlash2` & `HqK4V3`**: `gpustack/*-MLX-*-dynamic` repositories ship pre-validated `<model>/speculator/` `DFlash2` drafters and native MTP heads out of the box.

2. **Pick GSQ-RCO GGUF (`IQ3_XXS`, `IQ3_S`, `IQ2_S`, `IQ2_XXS`, `IQ1_M`) when you want to cross from NVMe MoE streaming into `FullResident`, or run 30B–35B models on `24–36 GiB` Macs**:
   - **Eliminating NVMe MoE streaming (biggest speedup win)**: A `~53.6 GiB` `MLX-4bit-dynamic` checkpoint (`NemoChonk-Nano-95B`) or `~86 GiB` checkpoint (`Hy4-Flash`) exceeds safe UMA on a `64 GiB` Mac and must stream routed experts from NVMe via `MoeSlotPool`. GSQ-RCO GGUF shrinks `NemoChonk-Nano-95B` to `~34.5 GiB` (`IQ3_XXS`) and `Hy4.1-Flash` to `~41.4–50.4 GiB` (`IQ2_XXS` / `IQ2_S`). Genie **automatically promotes fitting zero-copy `MAP_PRIVATE` GGUF MoE models to `FullResident`** (no `--no-expert-streaming` flag needed), outperforming streamed `MLX-4bit-dynamic` on `64 GiB` Macs by `+30–39%` while leaving headroom for `64k–128k` KV context.
   - **Unlocking 30B–35B models on `24–36 GiB` Macs**: `Swift-Qwen4-35B-A3B` (`IQ3_XXS` `~14.0 GiB` GPU + `38.2 GiB` NVMe PLE) and `Muse-Glimmer-1.5-30B` (`IQ3_XXS` `~11.8 GiB` text-only with `--no-vision`) bring 30B–35B quality down to `24 GiB` Macs without manual conversion.
   - **Cross-format `DFlash2` pairing guidance**: Pairing a GGUF backbone with a SafeTensors `DFlash2` drafter (`--speculative-hf`) yields strong lossless speedups (`1.7×–2.6×`) on **`Swift-Qwen4-35B-A3B`** and **`Muse-Glimmer-1.5-30B`** (`IQ3_XXS` / `IQ3_S` recommended). On full-resident **`NemoChonk-Nano-95B:IQ3_XXS`**, running plain (no external `DFlash2`) is faster for single-stream decode because `IQ3_XXS` logits diverge further from the `BF16` drafter (`DFlash2` still helps in streamed mode or on `:IQ3_S`). On `Hy4.1-Flash`, use the repository's native bundled GGUF `DFly2.1` drafter.

---

## Per-Model Execution & Attach Runbooks

Every command below works with `genie plan`, `genie serve`, `genie start` (background LaunchAgent), and `genie attach` (against a running `genie start` / `genie serve` daemon). For `genie attach`, include `--served-model-name <name>` (plus `--preload` if you want immediate download/load rather than lazy wake on first API request).

### 1. `Swift-Qwen4-35B-A3B` & `Qwen4-35B-A3B` (`qwen4_moe` / `qwen4exp`)

35B/3B hybrid GDN + QSA sparse MoE (`256` routed experts, `262K` native context) with `qwen3vl_merger` vision and NVMe-streamed Per-Layer Embeddings (PLE).

- **GSQ-RCO GGUF repositories**:
  - [`ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF) (flat 2-shard layout: Shard 1 backbone `~14.0–15.5 GiB` GPU + Shard 2 `BF16` `38.15 GiB` NVMe PLE + `mmproj-Qwen4-35B-A3B-BF16.gguf` `~0.86 GiB`)
  - [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) (Shard 1 backbone + optional `ngram/*-Q8_0` `20.27 GiB` PLE)
- **MLX Dynamic repositories**:
  - `Swift-Qwen4-35B-A3B`: [4bit](https://huggingface.co/gpustack/Swift-Qwen4-35B-A3B-MLX-4bit-dynamic) / [5bit](https://huggingface.co/gpustack/Swift-Qwen4-35B-A3B-MLX-5bit-dynamic) / [8bit](https://huggingface.co/gpustack/Swift-Qwen4-35B-A3B-MLX-8bit-dynamic)
  - `Qwen4-35B-A3B`: [4bit](https://huggingface.co/gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic) / [5bit](https://huggingface.co/gpustack/Qwen4-35B-A3B-MLX-5bit-dynamic) / [8bit](https://huggingface.co/gpustack/Qwen4-35B-A3B-MLX-8bit-dynamic) · [`mlx-community/Qwen4-35B-A3B-4bit`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit)
- **PLE disk & `--ple` notes**: PLE tables stay strictly out of GPU UMA (`BF16` `256 B/row` or `Q8_0` `136 B/row` or `IQ4_NL` `90 B/row`) and stream over `F_NOCACHE` `pread` + byte-budgeted Clock-LRU. Keep `~20–38 GiB` free SSD space when pulling GGUF PLE repos, or pass `--ple /path/to/ngram-Q8_0.gguf` for an explicit external PLE shard.
- **Vision & hybrid speculation**: Pass `--no-vision` on `24 GiB` Macs to save `~0.86 GiB` UMA and disable `mmproj` download/load. Pair GGUF backbones (`IQ3_XXS` / `IQ3_S` recommended) with SafeTensors `DFlash2` via `--speculative-hf RadixArk/Qwen4-35B-A3B-Dflash2`, or use `--no-speculative` when maximizing context headroom.
- **Reasoning & anti-overthinking**: Supports `reasoning_effort` (`off`, `low`, `medium`, `high`, `xhigh`) and Qwen XML `<tool_call>` parsing. For long coding-agent runs, bounded launch penalties (`--presence-penalty 0.2 --frequency-penalty 0.15 --suffix-repetition-length 256`) prevent `<think>` loops without penalizing earlier code context.

```sh
# 1) Plan UMA fit for GSQ-RCO GGUF (zero weight download)
genie plan --model-hf ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF:IQ3_XXS \
  --speculative-hf RadixArk/Qwen4-35B-A3B-Dflash2

# 2) Serve GSQ-RCO GGUF + hybrid SafeTensors DFlash2 (24-64 GiB Macs)
genie serve --model-hf ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF:IQ3_XXS \
  --speculative-hf RadixArk/Qwen4-35B-A3B-Dflash2 \
  --kv-format int8 --context 64k --concurrency 1 \
  --presence-penalty 0.2 --frequency-penalty 0.15 --suffix-repetition-length 256

# 3) Attach MLX 4bit-dynamic (auto-loads bundled DFlash2 + ANE/W4A8 on 48+ GiB Macs)
genie attach --served-model-name swift-qwen4 \
  --model-hf gpustack/Swift-Qwen4-35B-A3B-MLX-4bit-dynamic \
  --kv-format int8 --activation-format auto --context 128k --concurrency 2 \
  --temperature 0.6 --top-p 0.95 --top-k 20
```

### 2. `Hy4.1-Flash` & `Hy4-Flash` (`hy_v4_flash`)

Sparse LatentMoE + Absorbed MLA + DSA sparse attention + NVMe `BF16` Engram table + `hy_v4_flash` `mmproj` vision + bundled `DFly2.1` GGUF drafter (`hy_v4_next_dfly`, `schema_version = 2`, `fuse012`, rank-128 logit correction).

- **GSQ-RCO GGUF repository**: [`ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF) (`:IQ2_S` `~50.4 GiB` GPU, `:IQ2_XXS` `~41.4 GiB` GPU, plus `Hy4.1-flash-Engram-BF16.gguf` `~118 GiB` NVMe disk, `mmproj-Hy4.1-flash-{BF16,Q8_0}.gguf`, and `dfly-Hy4.1-flash-{BF16,Q8_0}.gguf`)
- **Upstream / MLX repositories**: [`tencent/Hy4-flash`](https://huggingface.co/tencent/Hy4-flash) · `inferencerlabs/Hy4-flash-MLX-Q4s` (`~86 GiB` GPU + `~118 GiB` NVMe Engram + bundled `dfly/`)
- **Engram SSD & `--ple` notes**: Reserve `~120 GiB` free SSD space for `Hy4.1-flash-Engram-BF16.gguf`; it stays strictly outside GPU UMA (`F_NOCACHE` `pread` + host Clock-LRU).
- **Speculation (`DFly2.1` GGUF) & `--speculative-hf` restriction**: `--model-hf ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF:<variant>` selectively downloads the preferred `dfly-Hy4.1-flash-BF16.gguf` sidecar automatically (`0` drafter bytes when `--no-speculative` is passed). SafeTensors `--speculative-hf` is not supported on `hy_v4_flash` GGUF; pass a local `--speculative /path/to/dfly-Hy4.1-flash-Q8_0.gguf` to pin `Q8_0` or `--no-speculative` on tight `64 GiB` runs.
- **Reasoning effort**: Accepts `"high"`, `"max"`, and `"no_think"`.

```sh
# 1) Plan 64 GiB full-resident fit (IQ2_XXS leaves wider KV headroom than IQ2_S)
genie plan --model-hf ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF:IQ2_XXS --kv-format int8

# 2) Serve Hy4.1-Flash GGUF with auto-discovered DFly2.1 BF16 drafter & NVMe Engram
genie serve --model-hf ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF:IQ2_XXS \
  --kv-format int8 --context 64k --concurrency 1

# 3) Attach with explicit local Q8_0 dfly or --no-speculative / --no-vision to maximize context
genie attach --served-model-name hy41-flash \
  --model-hf ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF:IQ2_S \
  --no-vision --no-speculative --kv-format int8 --context 64k --concurrency 1
```

### 3. `NemoChonk-Nano-95B-A7B-Preview` (`mistral_large5` / `nemochonk`)

95B/7B hybrid trunk (`32` Rank-3 Gated DeltaProduct + `8` NoPE Sparse-MQA with DSA `topk = 2048`, `28` LatentMoE layers with `512` top-10 2-matrix `ClampedSquaredRelu` experts + `1` shared expert, `3`-stream wide residual, `1M` native context) and lazy `30`-layer `pixtral` `mmproj`.

- **GSQ-RCO GGUF repository**: [`ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) (`:IQ3_XXS` `~34.5 GiB`, `:IQ3_S` `~37.2 GiB`, `:IQ2_S` `~31.7 GiB` — automatically promotes to full-resident zero-copy GPU execution on `64 GiB` Macs)
- **MLX Dynamic repositories**: [4bit](https://huggingface.co/gpustack/NemoChonk-Nano-95B-A7B-Preview-MLX-4bit-dynamic) / [5bit](https://huggingface.co/gpustack/NemoChonk-Nano-95B-A7B-Preview-MLX-5bit-dynamic) / [8bit](https://huggingface.co/gpustack/NemoChonk-Nano-95B-A7B-Preview-MLX-8bit-dynamic) (`~53.6 GiB` in `4bit-dynamic`; streams `MXFP4` experts on `64 GiB` Macs, full-resident on `96+ GiB`, includes native 3-token MoE-MTP)
- **Lazy `pixtral` vision**: Vision weights (`~3.1 GiB` `mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf`) stay unloaded (`0 B` UMA) during text-only traffic and load on demand upon the first `image_url` request (video / `--frames` are unsupported). Pass `--no-vision` to prevent downloading or admitting `mmproj` completely.
- **Speculation (`DFlash2` & native MoE-MTP)**: On full-resident `64 GiB` Macs running `:IQ3_XXS`, plain decode (no external drafter) is fastest for single-stream generation because `IQ3_XXS` logits diverge from the `BF16` drafter. Optional hybrid `--speculative-hf TensorFold/NemoChonk-Nano-95B-A7B-DFlash2` helps on streamed runs (`48 GiB` or memory-capped `64 GiB`) or `:IQ3_S`. On MLX checkpoints with built-in `mtp.layers.0`, Genie automatically uses native 3-token MoE-MTP (`--speculative-max-proposals 1..3`) when no external `DFlash2` fits or is provided. Disable speculation with `--no-speculative`.
- **Reasoning & tools**: Uses `tekken-num3` BPE tokenization, `[THINK]...[/THINK]` reasoning (`reasoning_effort`: `"none"` / `"minimal"` / `"low"` omit `[THINK]`; `"high"` / `"max"` enable it), and `[TOOL_CALLS]<name>[ARGS]<json_object>` tool calls.

```sh
# 1) Plan NemoChonk GSQ-RCO IQ3_XXS (auto-promotes full-resident on 64 GiB Macs)
genie plan --model-hf ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF:IQ3_XXS

# 2) Serve full-resident on 64 GiB Mac (peak single-stream decode without NVMe paging)
genie serve --model-hf ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF:IQ3_XXS \
  --kv-format int8 --context 128k --concurrency 2

# 3) Attach MLX 4bit-dynamic on 64-128 GiB Macs (auto-streams MXFP4 on 64 GiB, native MTP)
genie attach --served-model-name nemochonk \
  --model-hf gpustack/NemoChonk-Nano-95B-A7B-Preview-MLX-4bit-dynamic \
  --kv-format int8 --context 128k --concurrency 2
```

### 4. `Muse-Glimmer-1.5-30B` (`muse_glimmer` / `muse-glimmer`)

`52`-layer dense split-KV backbone (`39` SWA-2048 ring layers + `13` global NoPE paged layers, `1M+` native context) with `50`-layer perception tower supporting `image_url`, `frame_sequence`, and MP4/MOV `video_url` inputs (`2.0 fps`, up to `600` frames via macOS `AVFoundation` with zero `ffmpeg`).

- **GSQ-RCO GGUF repository**: [`ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) (`:IQ3_XXS` `~11.8 GiB` text / `~15.3 GiB` + `3.6 GiB` `mmproj`, `:IQ3_S` `~12.5 GiB` text, `:IQ2_S` `~11.0 GiB` text)
- **MLX Dynamic repositories**: [4bit](https://huggingface.co/gpustack/Muse-Glimmer-1.5-30B-MLX-4bit-dynamic) / [5bit](https://huggingface.co/gpustack/Muse-Glimmer-1.5-30B-MLX-5bit-dynamic) / [8bit](https://huggingface.co/gpustack/Muse-Glimmer-1.5-30B-MLX-8bit-dynamic) (`~17–18 GiB` in `4bit-dynamic`, bundled `<model>/speculator/` [`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant) — recommended on `32 GiB+` Macs)
- **`HqK4V3` compressed global KV**: One of two Genie architectures (alongside `qwen3_5` `head_dim ∈ {128, 256}`) supporting `--kv-format hqk4v3` (`4.41×`–`4.49×` smaller global KV pages and SSD Cold Tier snapshots vs `bf16`, preserving SWA-2048 rings untouched).
- **Hybrid `DFlash2` speculation**: Pair GGUF `:IQ3_XXS` or `:IQ3_S` with `--speculative-hf meta-models/Muse-Glimmer-1.5-30B-assistant` (`2.5×` lossless single-stream decode speedup via fused low-bit `gate+up+SwiGLU`).
- **Reasoning & tools**: Maps `reasoning_effort` (`low` → `8`, `medium` → `32`, `high` → `256`, `xhigh` → `512`) and parses recipient-channel streams (`to=self`, `to=commentary`, `to=<tool_name>` with `<atem:function_calls>` / `<atem:invoke>`).

```sh
# 1) Plan Muse-Glimmer GSQ-RCO IQ3_XXS + hybrid DFlash2 (text-only on 24 GiB Mac)
genie plan --model-hf ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF:IQ3_XXS \
  --no-vision --speculative-hf meta-models/Muse-Glimmer-1.5-30B-assistant

# 2) Serve GSQ-RCO GGUF on 24 GiB Mac (text-only + hybrid DFlash2)
genie serve --model-hf ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF:IQ3_XXS \
  --no-vision --speculative-hf meta-models/Muse-Glimmer-1.5-30B-assistant \
  --kv-format int8 --context 64k --concurrency 1

# 3) Attach MLX 4bit-dynamic on 32+ GiB Macs with HqK4V3 compressed global KV & W4A8 prefill
genie attach --served-model-name muse-glimmer \
  --model-hf gpustack/Muse-Glimmer-1.5-30B-MLX-4bit-dynamic \
  --kv-format hqk4v3 --activation-format auto --context 128k --concurrency 2
```

### 5. `DeepSeek-V4.1-Flash` (`deepseek41` GGUF)

763B sparse MoE + Absorbed MLA + DSA sparse attention + NVMe `IQ4_NL` Engram table + `deepseek41v` `mmproj` vision (`BF16` `~927 MiB` / `Q8_0` `~494 MiB`) + optional `dspark-*.gguf` drafter (`192+ GiB` full-resident recommended; streamable at `64+ GiB` via `MoeSlotPool`).

- **GSQ-RCO GGUF repository**: [`ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) (`:IQ1_M` `~113 GiB` GPU, `:IQ2_XXS`, plus `DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf` `~103 GiB` NVMe disk)
- **Reasoning effort & DSML tools**: Accepts numeric `reasoning_effort` (`1..=100`, default `75`), disable values (`0`, `"off"`, `"none"`, `"no_think"`), and aliases (`minimal`/`low`=`25`, `medium`=`50`, `high`=`75`, `xhigh`=`90`, `max`=`100`), plus parallel `<｜DSML｜ calls>` tool parsing.
- **Vision & DSpark**: Pass `--mmproj <path-to-Q8_0.gguf>` to save `~433 MiB` UMA over `BF16` or `--no-vision` for text-only. Local `dspark-*.gguf` drafters auto-discover when UMA fits (disabled on `--no-speculative`; `--speculative-hf` is SafeTensors-only and rejected on `deepseek41`).

```sh
# 1) Plan remote GGUF IQ1_M variant (zero weight download)
genie plan --model-hf ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF:IQ1_M --kv-format int8

# 2) Serve via Hugging Face Hub (selective shard + Engram + mmproj download)
genie serve --model-hf ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF:IQ1_M \
  --kv-format int8 --context 128k --concurrency 2

# 3) Attach local sharded GGUF with explicit Engram PLE & Q8_0 mmproj
genie attach --served-model-name deepseek41 \
  --model ./DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/IQ1_M/DeepSeek-V4.1-Flash-1214-IQ1_M-00001-of-00005.gguf \
  --ple ./DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf \
  --mmproj ./DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf \
  --kv-format int8 --context 128k --concurrency 2
```

### 6. `Qwen3.8-Flash-Next` (`qwen4exp` GGUF)

Hybrid GDN + QSA sparse MoE GGUF with split NVMe `IQ4_NL` PLE Shard 2 (`~27–28.8 GiB` SSD) and `qwen3vl_merger` `mmproj` (`BF16`).

- **GSQ-RCO GGUF repositories**:
  - [`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF) (single-variant `IQ1_M`, `~28 GiB` GPU + SSD PLE; fits `48+ GiB` Macs)
  - [`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) (`:IQ2_XS`, `:IQ3_XXS`, `:IQ3_S`; `48–192+ GiB` Macs)
- **Notes**: Split Shard 2 stays on SSD (`F_NOCACHE` `pread` + `90 B/row` Clock-LRU; override with `--ple <path>`). Supports `reasoning_effort` (`off`, `low`, `medium`, `high`, `xhigh`) and Qwen XML `<tool_call>` parsing.

```sh
# 1) Plan Coder IQ1_M (single-variant repo omits :variant)
genie plan --model-hf ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF --kv-format int8

# 2) Serve Coder IQ1_M on 48-64 GiB Macs
genie serve --model-hf ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF \
  --kv-format int8 --context 128k --concurrency 2

# 3) Attach unpruned IQ3_XXS on 96+ GiB Macs (or text-only with --no-vision)
genie attach --served-model-name qwen38-flash-next \
  --model-hf ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_XXS \
  --kv-format int8 --context 128k --concurrency 2
```

### 7. `Qwen3.8-27B` & `Qwen3.5` (`qwen3_5`)

Dense hybrid Gated DeltaNet + Full Attention models (`Qwen3.8-27B`, `Qwen3.5-27B`, `Qwen3.5-9B`, `Qwen3.6-35B-A3B`) with native Apple9+ ANE FFN co-prefill (`Q4G64`), Metal 4 `W4A8` (`--activation-format auto`), and `HqK4V3` KV support (`head_dim ∈ {128, 256}`).

- **Repositories**: [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) · [`mlx-community/Qwen3.8-27B-4bit`](https://huggingface.co/mlx-community/Qwen3.8-27B-4bit) (`~19.2 GiB`), [`mlx-community/Qwen3.5-27B-4bit`](https://huggingface.co/mlx-community/Qwen3.5-27B-4bit), [`mlx-community/Qwen3.5-9B-4bit`](https://huggingface.co/mlx-community/Qwen3.5-9B-4bit), [`mlx-community/Qwen3.6-35B-A3B-4bit`](https://huggingface.co/mlx-community/Qwen3.6-35B-A3B-4bit)
- **Speculators**: `incoai/Qwen3.8-27B-DFlash2` (`Qwen3.8-27B`), `incoai/Qwen3.6-35B-A3B-DFlash2` (`Qwen3.6-35B-A3B`)

```sh
# 1) Plan Qwen3.8-27B + DFlash2 on 32-64 GiB Macs
genie plan --model-hf mlx-community/Qwen3.8-27B-4bit \
  --speculative-hf incoai/Qwen3.8-27B-DFlash2 --kv-format int8

# 2) Serve Qwen3.8-27B with W4A8 prefill + DFlash2 + anti-overthinking penalties
genie serve --model-hf mlx-community/Qwen3.8-27B-4bit \
  --speculative-hf incoai/Qwen3.8-27B-DFlash2 \
  --kv-format int8 --activation-format auto --context 128k --concurrency 2 \
  --presence-penalty 0.2 --frequency-penalty 0.15 --suffix-repetition-length 256

# 3) Attach compact Qwen3.5-9B for fast low-UMA daily chat
genie attach --served-model-name qwen35-9b \
  --model-hf mlx-community/Qwen3.5-9B-4bit --kv-format int8 --context 64k --concurrency 2
```

### 8. `Clover-35B-A3B-Preview` (`clover_moe`)

Block-diffusion hybrid MoE (`30` BD-GDN + `10` Full GQA layers, `256` experts top-8 + `1` shared expert, `128K` native context, text-only) running **native self-speculative decoding** with zero external drafter.

- **MLX Dynamic repositories**: [4bit](https://huggingface.co/gpustack/Clover-35B-A3B-Preview-MLX-4bit-dynamic) / [5bit](https://huggingface.co/gpustack/Clover-35B-A3B-Preview-MLX-5bit-dynamic) / [8bit](https://huggingface.co/gpustack/Clover-35B-A3B-Preview-MLX-8bit-dynamic) (`~19 GiB` `4bit`, `~23 GiB` `5bit`, `~35 GiB` `8bit`) · [`Diffuspace/Clover-35B-A3B-Preview`](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview)
- **Self-speculative caveats**: External `--speculative` and `--speculative-hf` flags are rejected on `clover_moe`. Roofline auto-width keeps single-stream decode (`c = 1`) at `W = 16` and switches concurrent decode (`c >= 4`) to batched AR (`width = 1`) unless `--speculative-max-proposals <2..=16>` overrides it. Pass `--no-speculative` for pure causal AR (`width = 1`). Optional env overrides: `GENIE_CLOVER_ACCEPTANCE=<entropy|exact>`, `GENIE_CLOVER_VERIFY_EXPERTS=<1..=256>`, `GENIE_CLOVER_PENALTIES=<on|off>`.

```sh
# 1) Plan Clover 4bit-dynamic (24+ GiB Macs)
genie plan --model-hf gpustack/Clover-35B-A3B-Preview-MLX-4bit-dynamic --kv-format int8

# 2) Serve Clover self-speculative with 128K context
genie serve --model-hf gpustack/Clover-35B-A3B-Preview-MLX-4bit-dynamic \
  --kv-format int8 --context 128k --concurrency 2

# 3) Attach 5bit-dynamic on 48-64+ GiB Macs with explicit verify width 16
genie attach --served-model-name clover \
  --model-hf gpustack/Clover-35B-A3B-Preview-MLX-5bit-dynamic \
  --kv-format int8 --speculative-max-proposals 16 --context 128k --concurrency 1
```

### 9. `Inkling-2-Mini` (`inkling2_loop`) & `MiniCPM5-15B-A2.5B` (`minicpm5_moe`)

Compact MoE models ideal for `16–32 GiB` Macs and low-latency local agents.

- **`Inkling-2-Mini`**: Looped sparse MoE ([4bit](https://huggingface.co/gpustack/Inkling-2-Mini-MLX-4bit-dynamic) / [5bit](https://huggingface.co/gpustack/Inkling-2-Mini-MLX-5bit-dynamic) / [8bit](https://huggingface.co/gpustack/Inkling-2-Mini-MLX-8bit-dynamic), `~15.7 GiB` `4bit`, text + vision, supports `DFlash2` `incoai/Inkling-2-Mini-DFlash2` or bundled `<model>/speculator/`). Maps `reasoning_effort` presets (`none`=`0`, `minimal`=`0.1`, `low`=`0.2`, `medium`=`0.7`, `high`=`0.9`, `xhigh`/`max`=`0.99`).
- **`MiniCPM5-15B-A2.5B`**: 15B/2.5B sparse MoE ([4bit](https://huggingface.co/gpustack/MiniCPM5-15B-A2.5B-MLX-4bit-dynamic) / [5bit](https://huggingface.co/gpustack/MiniCPM5-15B-A2.5B-MLX-5bit-dynamic) / [8bit](https://huggingface.co/gpustack/MiniCPM5-15B-A2.5B-MLX-8bit-dynamic) · [`openbmb/MiniCPM5-15B-A2.5B-MLX`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-MLX), `~8.6 GiB` `4bit`, text-only). Fits `16 GiB` Macs at full `FullResident` / streamed headroom without an external speculator.

```sh
# 1) Plan and attach MiniCPM5 on 16-32 GiB Macs
genie plan --model-hf gpustack/MiniCPM5-15B-A2.5B-MLX-5bit-dynamic --kv-format int8
genie attach --served-model-name minicpm5 \
  --model-hf gpustack/MiniCPM5-15B-A2.5B-MLX-5bit-dynamic \
  --kv-format int8 --context 64k --concurrency 1

# 2) Serve Inkling-2-Mini with bundled or external DFlash2
genie serve --model-hf gpustack/Inkling-2-Mini-MLX-4bit-dynamic \
  --kv-format int8 --context 64k --concurrency 1

# 3) Attach Inkling-2-Mini (4bit) with explicit DFlash2 on 24-32+ GiB Macs
genie attach --served-model-name inkling2 \
  --model-hf mlx-community/Inkling-2-Mini-4bit \
  --speculative-hf incoai/Inkling-2-Mini-DFlash2 \
  --kv-format int8 --context 64k --concurrency 2
```

### 10. `Clef-2` & `Clef-Flash` (Decision / SystemOne)

Single-pass calibrated `noul`, `choice`, and `score` decision models served exclusively on `POST /v1/systemone` (`kind: "decision"`). Requests to `/v1/chat/completions`, `/v1/responses`, or `/v1/messages` are rejected with HTTP `400` without waking sleeping models.

- **Repositories**:
  - `Clef-Flash`: [4bit](https://huggingface.co/gpustack/Clef-Flash-MLX-4bit-dynamic) / [5bit](https://huggingface.co/gpustack/Clef-Flash-MLX-5bit-dynamic) / [8bit](https://huggingface.co/gpustack/Clef-Flash-MLX-8bit-dynamic) · [`Cloudflare/clef-flash`](https://huggingface.co/Cloudflare/clef-flash) (`~7.0 GiB`, `16+ GiB` Macs, `qwen3_5`)
  - `Clef-2`: [4bit](https://huggingface.co/gpustack/Clef-2-MLX-4bit-dynamic) / [5bit](https://huggingface.co/gpustack/Clef-2-MLX-5bit-dynamic) / [8bit](https://huggingface.co/gpustack/Clef-2-MLX-8bit-dynamic) · [`Cloudflare/clef-2`](https://huggingface.co/Cloudflare/clef-2) (`~31 GiB` `4bit`, `24+ GiB` Macs, `qwen4_moe` with `4-track` prefix cache)
- **Notes**: `genie plan` automatically reserves `joint_head.safetensors`, applies zero speculative/decode reserves, targets `64k` default context (up to native max), and selects `--activation-format auto` on Apple10+. `genie generate` refuses decision checkpoints.

```sh
# 1) Plan Clef-Flash (16 GiB+) or Clef-2 (24 GiB+)
genie plan --model-hf Cloudflare/clef-flash
genie plan --model-hf gpustack/Clef-2-MLX-4bit-dynamic --kv-format int8

# 2) Co-locate Clef-Flash alongside a coding model on 32-64 GiB Macs
genie start --port 8000 --max-loaded-models 2
genie attach --served-model-name clef-flash --model-hf Cloudflare/clef-flash --context 64k
```

### 11. `Cohere Transcribe 2.0` & `Nano` (`cohere_asr_v2`)

Pure-Rust audio decoding (`WAV`, `FLAC`, `MP3`, `M4A/AAC-LC`, `OGG` — zero `ffmpeg`) across 14 languages (`ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh`) with `10ms` / `80ms` timestamps and forced word alignment.

- **Repositories**:
  - `Cohere-Transcribe-2.0`: [4bit](https://huggingface.co/gpustack/Cohere-Transcribe-2.0-MLX-4bit-dynamic) / [5bit](https://huggingface.co/gpustack/Cohere-Transcribe-2.0-MLX-5bit-dynamic) / [8bit](https://huggingface.co/gpustack/Cohere-Transcribe-2.0-MLX-8bit-dynamic) (`~1.24 GiB` in 4-bit)
  - `Cohere-Transcribe-2.0-Nano`: [4bit](https://huggingface.co/gpustack/Cohere-Transcribe-2.0-Nano-MLX-4bit-dynamic) / [5bit](https://huggingface.co/gpustack/Cohere-Transcribe-2.0-Nano-MLX-5bit-dynamic) / [8bit](https://huggingface.co/gpustack/Cohere-Transcribe-2.0-Nano-MLX-8bit-dynamic) (`~362 MiB` in 4-bit)
- **Notes**: Tiny footprint allows `genie attach` alongside any generative model under `--max-loaded-models 2` (or `auto`). Use `genie transcribe` for CLI runs or `POST /v1/audio/transcriptions` and `POST /v1/audio/alignments` when served.

```sh
# 1) One-shot CLI transcription with word timestamps
genie transcribe --model-hf gpustack/Cohere-Transcribe-2.0-Nano-MLX-4bit-dynamic \
  sample.wav --timestamps word

# 2) Attach ASR model alongside a chat/coding model
genie attach --served-model-name cohere-asr \
  --model-hf gpustack/Cohere-Transcribe-2.0-MLX-4bit-dynamic
```

### 12. Specialized Coding, Security & Agentic Models

Ready-to-run `MLX-dynamic` checkpoints under [`gpustack/genie`](https://huggingface.co/collections/gpustack/genie) preserve sensitive trunk/gate projections at higher bit-widths and ship bundled speculative drafters (`speculator/` or native MTP):

- **`Swift-Qwen4-35B-A3B`**: [4bit](https://huggingface.co/gpustack/Swift-Qwen4-35B-A3B-MLX-4bit-dynamic) / [5bit](https://huggingface.co/gpustack/Swift-Qwen4-35B-A3B-MLX-5bit-dynamic) / [8bit](https://huggingface.co/gpustack/Swift-Qwen4-35B-A3B-MLX-8bit-dynamic) · [GGUF](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF) (`ukisai/Swift-Qwen4-35B-A3B` + bundled `DFlash2`) — concise thinking (`-54%` thinking tokens) and stronger terminal/agentic coding (`24–64+ GiB` Macs; see [Section 1](#1-swift-qwen4-35b-a3b--qwen4-35b-a3b-qwen4_moe--qwen4exp)).
- **`Cyber-Frost-35B`**: [4bit](https://huggingface.co/gpustack/Cyber-Frost-35B-MLX-4bit-dynamic) / [5bit](https://huggingface.co/gpustack/Cyber-Frost-35B-MLX-5bit-dynamic) / [8bit](https://huggingface.co/gpustack/Cyber-Frost-35B-MLX-8bit-dynamic) (`Blackfrost-AI/Cyber-Frost-35B` on `qwen4_moe` + bundled `Blackfrost-AI/Cyber-Frost-35B-DFlash2`, `~20.2 GiB` GPU + `~11 GiB` SSD PLE) — cybersecurity auditing, vulnerability analysis, and security engineering (`24–64+ GiB` Macs).
- **`Qwen3.8-27B-Coder390`**: [4bit](https://huggingface.co/gpustack/Qwen3.8-27B-Coder390-MLX-4bit-dynamic) / [5bit](https://huggingface.co/gpustack/Qwen3.8-27B-Coder390-MLX-5bit-dynamic) / [8bit](https://huggingface.co/gpustack/Qwen3.8-27B-Coder390-MLX-8bit-dynamic) (`qwen3_5` + bundled `DFlash2-FP8`, `~19.2 GiB` in 4-bit) — efficient-thinking coding and software engineering (`32–64+ GiB` Macs).
- **`DaisyRose-27B`**: [4bit](https://huggingface.co/gpustack/DaisyRose-27B-MLX-4bit-dynamic) / [5bit](https://huggingface.co/gpustack/DaisyRose-27B-MLX-5bit-dynamic) / [8bit](https://huggingface.co/gpustack/DaisyRose-27B-MLX-8bit-dynamic) (`RadixArk/DaisyRose-27B` on `qwen3_5` + native 1-layer MTP, `~19.2 GiB` in 4-bit) — agentic multi-turn tool use and task execution (`32–64+ GiB` Macs).

```sh
# 1) Plan and serve Cyber-Frost-35B for cybersecurity auditing (auto-loads bundled DFlash2)
genie plan --model-hf gpustack/Cyber-Frost-35B-MLX-4bit-dynamic --kv-format int8
genie serve --model-hf gpustack/Cyber-Frost-35B-MLX-4bit-dynamic \
  --kv-format int8 --activation-format auto --context 128k --concurrency 2

# 2) Attach Qwen3.8-27B-Coder390 (auto-loads bundled DFlash2-FP8)
genie attach --served-model-name coder390 \
  --model-hf gpustack/Qwen3.8-27B-Coder390-MLX-4bit-dynamic \
  --kv-format int8 --activation-format auto --context 128k --concurrency 2

# 3) Attach DaisyRose-27B for agentic multi-turn tool execution (uses native 1-layer MTP)
genie attach --served-model-name daisyrose \
  --model-hf gpustack/DaisyRose-27B-MLX-4bit-dynamic \
  --kv-format int8 --activation-format auto --context 128k --concurrency 2
```

### Teacher-Forced Perplexity (`genie eval-ppl`)

Run teacher-forced token perplexity (`NLL` / `PPL` JSON summary) on local or Hugging Face MLX and GGUF checkpoints (`muse_glimmer` / `muse-glimmer`, `qwen4_moe` / `qwen4exp`, `deepseek41`, `mistral_large5` / `nemochonk`):

```sh
# 1) Evaluate an MLX checkpoint with HqK4V3 KV
genie eval-ppl --model-hf gpustack/Muse-Glimmer-1.5-30B-MLX-4bit-dynamic \
  --corpus ./corpus.txt --max-tokens 4096 --kv-format hqk4v3

# 2) Evaluate a GSQ-RCO GGUF checkpoint directly
genie eval-ppl --model-hf ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF:IQ3_XXS \
  --corpus ./corpus.txt --max-tokens 4096 --kv-format int8
```
