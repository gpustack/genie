# Serving and Generation

The `genie` binary runs local inference on Apple Silicon using embedded Metal kernel libraries.

## System Requirements

`genie` ships a single `arm64` macOS binary that adapts to the host OS and GPU family at runtime:

| Support Tier | macOS / Metal | Runtime Capabilities |
| --- | --- | --- |
| **Recommended** | **macOS 26.0+ (Tahoe / Metal 4.0)** | Full Metal 4 tensor-operations acceleration (`genie-tensor.metallib`) on Apple10+ (M5 / M5 Max), `MTLResidencySet` residency sets, and peak prefill/decode throughput. |
| **Compatible (Enhanced)** | **macOS 15.0+ (Sequoia / Metal 3.2)** | Baseline Metal 3.1 kernel library (`genie.metallib`) plus hardware `MTLResidencySet` support. |
| **Compatible (Minimum)** | **macOS 14.0+ (Sonoma / Metal 3.1)** | Baseline Metal 3.1 kernel library (`genie.metallib`) with graceful no-op fallback when `MTLResidencySet` is absent. |

> **Upgrade note:** macOS 26.0+ (Metal 4.0) is strongly recommended for the best performance and driver stability. If you experience degraded throughput or Metal driver/runtime errors on an older macOS release (macOS 14.x or 15.x), upgrade macOS to the latest supported release.

Build from a repository checkout:

```sh
cargo build --release -p genie
```

The built binary is `target/release/genie`, or run directly with `cargo run -p genie -- <subcommand> ...`.

## Version and Help

```sh
genie --version
genie --help
genie <subcommand> --help
```

`--version` (`-V`) prints the binary version, git short SHA, and SHA-256 digests of every embedded Metal kernel library without opening a GPU device. `genie --help` (`-h`) lists available subcommands, and `genie <subcommand> --help` prints detailed flags for that subcommand.

## Hardware-Aware Runtime Planning (`genie plan`)

Before downloading or launching a model, inspect what configuration fits your Mac's Unified Memory (UMA) without downloading any weight files:

```sh
# Preview recommended config & max context matrix for a remote HF repo (SafeTensors or GGUF) or local GGUF shards:
genie plan --model-hf gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic
genie plan --model-hf ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF
genie plan --model-hf ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_XXS
genie plan gpustack/MiniCPM5-15B-A2.5B-MLX-5bit-dynamic
genie plan --model /path/to/IQ1_M/DeepSeek-V4.1-Flash-1214-IQ1_M-00001-of-00005.gguf \
  --ple /path/to/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf \
  --mmproj /path/to/mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf --json

# Preview with explicit constraints or machine-readable JSON output:
genie plan --model-hf gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic --kv-format int8 --concurrency 4
genie plan --model-hf gpustack/MiniCPM5-15B-A2.5B-MLX-5bit-dynamic --json
```

- **Zero-download remote inspection & GGUF v3 metadata planning**: For uncached `--model-hf` specs, `genie plan` fetches only `config.json`, file sizes, and tiny `.safetensors` headers — or, for GGUF-only repos (`<owner>/<repo>[:<variant>][/<subdir>][@<revision>]`), bounded HTTP Range GGUF v3 headers (`0` payload bytes fetched) — separating GPU-resident backbone bytes, `mmproj` projector bytes, and external NVMe PLE/Engram Shard bytes (and streamable MoE routed experts). For local GGUF v3 checkpoints (`deepseek41` and `qwen4exp`), `genie plan` parses split-shard headers directly without `config.json`, separating GPU UMA backbone weights (plus any explicit or auto-discovered `deepseek41v` or `qwen3vl_merger` `mmproj` projector bytes, unless `--no-vision` is passed, and compatible `dspark-*.gguf` drafter bytes unless `--no-speculative` is passed or omitted by the physical UMA gate when `MoeSlotPool` would shrink below one verify working set) (`model.resident_weight_bytes`) from external NVMe `per_layer_token_embd.weight` PLE/Engram bytes (`model.engram_nvme_bytes`) and per-lane SWA/KV/indexer budgets (`recommended.session_state_bytes`).
- **Strict OS headroom reserve**: The planner budgets against `min(working_set, 75% × total_UMA) − max(10% × total_UMA, 2 GiB) − 512 MiB` so macOS and other desktop apps always keep `>= 35%` of total UMA free.
- **Wave-First Default-Lazy MoE streaming**: Across all seven sparse MoE architectures (`inkling2_loop`, `hy_v4_flash`, `clover_moe`, `qwen4_moe` / `qwen4exp` GGUF / `Clef-2`, `minicpm5_moe`, `deepseek41` GGUF, and `mistral_large5` / `NemoChonk-Nano-95B-A7B-Preview`), `plan`, `serve`, `start`, `attach`, and `generate` share one joint UMA solver that evaluates `(waves, context, kv_format, activation_format, cached_state_format, concurrency)` against physical MoE working-set bounds (`B_moe_min`, coupon-collector `B_moe_sustain`, and `W_prefill = max_l ceil(E_l / S_l)`), allocating a demand-paged `MoeSlotPool` under macOS's `60%` anonymous VM ceiling with zero cold expert reads during `open()`. When headroom covers all routed experts, Identity-Slot Mode (`slot = expert_id`) faults experts lazily and promotes each layer in-place (`0` copies) to the zero-indirection `FullResident` fast path once populated; for `Auto` GGUF checkpoints whose full backbone fits UMA (and `device.max_buffer_length()`), Genie promotes directly to 100%-fit zero-copy `MAP_PRIVATE` `FullResident` with zero anonymous `MoeSlotPool` duplication while keeping `RawSplit` streaming active whenever `slots < num_experts`. Under `--max-loaded-models >= 2`, each model keeps its full single-model optimal plan rather than statically halving budgets: models co-reside automatically whenever their combined footprints fit safe UMA (for example a 35B MoE alongside an ASR/decision model, or two MoE models with explicit `GENIE_EXPERT_CACHE_BYTES` caps), and `ModelManager` cleanly evicts idle models on demand when waking another large model exceeds safe UMA. Pass `--no-expert-streaming` (`GENIE_NO_EXPERT_STREAMING=1`) as the sole opt-out for eager `FullResident` loading, or set `GENIE_EXPERT_CACHE_BYTES` for an explicit pool cap (cannot be combined with `--no-expert-streaming`).
- **Automatic runtime planning on `serve` / `start` / `attach`**: Whenever `--context`, `--kv-format`, `--activation-format`, `--cached-state-format`, or `--concurrency` are omitted, Genie automatically solves them for the host Mac—preferring `bf16` KV + `bf16` activations + `exact` cached GDN state at the model's target context (up to `256K` for generative models, or `64K` default target context for non-autoregressive `decision` models while retaining full native `--context` up to `max_position_embeddings`), and stepping down concurrency or KV/state precision only when UMA is tight. For `decision` checkpoints (such as `Cloudflare/clef-flash` and `Cloudflare/clef-2`), `genie plan` automatically budgets `joint_head.safetensors` locally and remotely, applies zero decode/speculator reserves, and selects `auto` activations (`W4A8`/`PlanarQ5 W5A8` on trunk projections with exact `FP16` activations on sensitivity-promoted `Q6`/`Q8` layers) on Apple10+. Any explicitly passed CLI flag or `GENIE_*` environment variable is strictly honored as a hard constraint.

## Local Models, Prefix Caches & Live Status (`genie model` / `cache` / `ps`)

```sh
# Pre-download a Hugging Face Hub model into the standard HF Hub cache (zero GPU usage):
genie model pull --model-hf gpustack/Swift-Qwen4-35B-A3B-MLX-4bit-dynamic

# List locally cached models across HF Hub cache and ~/.cache/genie/models (`ls` is optional):
genie model
genie model ls

# Inspect one cached model's directory tree and file sizes (`tree -h` style, follows HF symlinks):
genie model gpustack/Swift-Qwen4-35B-A3B-MLX-4bit-dynamic

# Remove one or more locally cached models (or --all; prompts for confirmation; add -y to skip):
genie model rm gpustack/Inkling-2-Mini-MLX-4bit-dynamic
genie model rm --all

# List SSD cold-tier prefix caches (`ls` is optional; add -w to watch live):
genie cache
genie cache ls --watch --interval 500ms

# Remove one prefix cache by ID/prefix/model label, or remove all (prompts unless -y):
genie cache rm 55f5d8360430
genie cache rm --all

# Show htop-style live service, RSS / CPU / Apple Silicon GPU, and cold-tier prefix cache status:
genie ps
genie ps --watch
genie ps --watch --interval 500ms

# Print copy-pasteable `genie attach ... --replace` commands for attached models:
genie ps --args
genie ps --args qwen4
```

- `genie model` (`genie model ls` / `list`) inspects `$HF_HUB_CACHE` / `$HF_HOME/hub` / `~/.cache/huggingface/hub` and `~/.cache/genie/models`, reporting disk usage, model name, architecture, quantization, vision capability (`+vision` badge, including `qwen4exp` and `deepseek41` checkpoints with compatible `mmproj`), bundled speculator status (including compatible GGUF DSpark sidecars), readiness, size, and cache source.
- `genie model <name>` renders a `tree -h`-style file hierarchy for a locally cached model (accepting the full `owner/repo` name or a unique repo-name suffix), recursively expanding subdirectories and dereferencing Hugging Face Hub blob symlinks so real weight sizes are shown.
- `genie model pull --model-hf <owner/repo[:variant][/subdir][@rev]> [--speculative-hf <owner/repo[/subdir][@rev]>]` pre-downloads a model (including GGUF repos with optional `:variant` selection) and optional drafter directly into the standard Hugging Face Hub cache (`$HF_HUB_CACHE` / `$HF_HOME/hub` / `~/.cache/huggingface/hub`) via `hf-hub`/Xet without opening a Metal device or starting a server, rendering a live progress bar on interactive terminals and honoring `GENIE_MODEL_HF`, `GENIE_SPECULATIVE_HF`, and standard `HF_*` environment variables. Pressing Ctrl-C cleanly stops the transfer while keeping resumable `.incomplete` blobs in the cache.
- `genie model rm (<name>... | --all) [-y|--yes] [--control-socket <path>]` deletes selected (or all) cached models and prunes unreferenced shared HF blobs while strictly preserving `datasets--*` and other cached models. It refuses to delete models or drafters referenced by a running Genie service or `attached-models.json` and prompts for confirmation unless `-y` / `--yes` is passed.
- `genie cache` (defaults to `genie cache ls` / `list`) accepts `[-w|--watch] [--interval <duration>] [--prefix-cache-cold-dir <path>]` to inspect `~/.cache/genie/prefix-cache` (or the active LaunchAgent / `--prefix-cache-cold-dir` directory), showing each scoped prefix cache's short ID, model label, entry count, chunk count, disk usage, and last update time (with optional live refresh until Ctrl-C).
- `genie cache rm (<id|model>... | --all) [-y|--yes] [--prefix-cache-cold-dir <path>] [--control-socket <path>]` removes selected (or all) SSD cold-tier prefix caches. It accepts a full cache ID, unique ID prefix, or unique model label, refuses removal while a loaded model actively holds the cache directory, and prompts for confirmation unless `-y` / `--yes` is passed.
- `genie ps [-w|--watch] [--interval <duration>] [--control-socket <path>]` shows an `htop`-style dashboard with live CPU/GPU/UMA/SSD meters, active LaunchAgent / foreground `genie serve` processes, and every attached model with its kind (`generation` / `decision` / `transcription`) and live wake state (`loaded` / `loading` / `sleeping`). Use `genie ps --args [model]` (mutually exclusive with `-w`/`--watch`) to print ready-to-copy `genie attach ... --replace` commands so you can inspect, tweak flags, and re-apply a model's configuration cleanly.

### Downloading Specific GGUF Quant Variants (`--model-hf`)

Every model-loading command (`genie plan`, `genie model pull`, `genie serve`, `genie start`, `genie attach`, `genie generate`, and `genie eval-ppl`, as well as `GENIE_MODEL_HF`) accepts Hugging Face GGUF specifications in the form `<owner>/<repo>[:<variant>][/<subdir>][@<revision>]`:

```sh
# Single-quant GGUF repo — omit :variant to auto-select the sole build
genie plan --model-hf ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF
genie model pull --model-hf ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF

# Multi-quant subdirectory repo (for example IQ3_S/, IQ3_XXS/, IQ2_XS/) — pick one with :variant (case-insensitive)
genie plan --model-hf ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_XXS
genie serve --model-hf ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_XXS --context 131072

# Multi-quant flat repo (multiple quant files in the repo root) — pick one with :variant
genie attach --served-model-name deepseek41 --model-hf ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF:IQ1_S

# Combine :variant with a pinned Git revision (@<rev>) or text-only download (--no-vision skips mmproj)
genie model pull --model-hf ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ2_XS@main --no-vision
```

- **Auto-select vs explicit `:variant`**: If a GGUF repo contains a single quant build, omitting `:variant` selects it automatically. If a repo contains multiple quant builds (either one subdirectory per quant or multiple flat quant files in the root), omitting `:variant` prints the available quant variants and exits without downloading any weights; pass `:<variant>` (case-insensitive, e.g. `:IQ3_XXS` or `:iq1_s`) or a `/subdir` path to select one.
- **Selective shard & sidecar downloads**: Genie inspects the repository file tree first and downloads **only** the selected variant's backbone shards (`00001-of-0000N`..`N`), any required shared PLE/Engram shard (`*Engram*.gguf` / split PLE shard), and the highest-precision compatible `mmproj` projector (`BF16 > Q8_0`, skipped when `--no-vision` is passed). Other quant builds and unrelated drafter GGUFs in the same repository are never downloaded.
- **Multi-variant coexistence & offline reuse**: Multiple `:variant` builds from the same Hugging Face repository coexist in `$HF_HUB_CACHE` and can be attached concurrently under distinct `--served-model-name` entries without colliding. Once cached, `HF_HUB_OFFLINE=1` reuses the exact requested variant locally without network access.

## Shell Completion (`genie completion`)

Genie ships built-in completion scripts for `zsh` and `bash` covering all subcommands, flags, enum values, path arguments, and attached model names from `attached-models.json`. `genie start` and `make package install` automatically detect `$SHELL` and install completion idempotently (pass `--no-completion` or set `GENIE_NO_SHELL_COMPLETION=1` to opt out):

```sh
# Auto-detect your shell ($SHELL) and install idempotently into ~/.zshrc or ~/.bash_profile:
genie completion install

# Or target a specific shell, or remove Genie's completion block cleanly:
genie completion install zsh
genie completion uninstall

# Manual setup without editing RC files:
eval "$(genie completion zsh)"
# eval "$(genie completion bash)"
```

## On-Demand Model Wake (`genie attach` / `genie detach`)

Genie can boot empty (`genie serve` or `genie start` with no `--model` / `--model-hf`) and dynamically manage multiple attached models over an owner-only (`0600`) local Unix Domain Socket (`~/.cache/genie/control.sock`):

```sh
# Boot empty (0 GPU memory used; restores any persisted models in `sleeping` state):
genie start --port 8000

# Register models for on-demand wake (wakes automatically on first matching API request):
genie attach --served-model-name qwen4 --model-hf gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic
genie attach --served-model-name inkling --model-hf gpustack/Inkling-2-Mini-MLX-4bit-dynamic --preload

# Replace an existing attached model name:
genie attach --served-model-name qwen4 --model /path/to/checkpoint --replace

# Inspect attached models, live wake states, and copy-pasteable attach flags:
genie ps
genie ps --args

# Detach and unload one or all models from Metal memory:
genie detach --served-model-name inkling
genie detach --all
```

- **Local-only UDS control plane**: All management calls (`status`, `attach`, `detach`) use `--control-socket` (default `~/.cache/genie/control.sock`, env `GENIE_CONTROL_SOCKET`). External inference ports (`0.0.0.0:8000`) never expose admin endpoints.
- **Persistent sleeping registry**: Attached specifications are saved atomically to `--registry` (default `~/.cache/genie/attached-models.json`, env `GENIE_REGISTRY`) and restored in `sleeping` state on restart.
- **Two-level token-aware scheduling, model-kind separation, serialized transitions & UMA budgeting**: OpenAI (`/v1/models`, `/v1/chat/completions`, `/v1/responses`), Anthropic (`/v1/messages`, `/v1/messages/count_tokens`), SystemOne (`/v1/systemone`), and Audio (`/v1/audio/transcriptions`, `/v1/audio/alignments`) requests route dynamically by `model`. Every attached model records its `kind` (`generation`, `decision`, or `transcription`) persistently in `attached-models.json`; mismatched endpoints (such as sending `/v1/chat/completions` to a `decision` or `transcription` model, or `/v1/audio/*` to a `generation` model) return `400` immediately **before waking a sleeping model**. Single-model and uncontended warm traffic takes an inline O(1) fast path with zero queueing or `spawn_blocking` overhead. Metal load/unload transitions are globally serialized so an evicted model finishes shutting down (spilling live hot prefix leaves to SSD cold tier) before the next model opens. `--max-loaded-models` defaults to `1` (pass `2` or `auto` on large-UMA Macs for co-residency, e.g., keeping one generative model and one Clef decision model warm simultaneously). Un-drained resident models keep a `5s` post-active idle grace window to bridge multi-turn agent tool-execution gaps, while already-idle (`>= 5s`) or drained models switch immediately (`0 ms`). Under concurrent multi-model traffic, requests queue per model, resident models amortize the round-trip switch cost (`max(2 × T_resident, T_resident + T_waiting)`, capped at `60s`) before entering anchor-based Smart Drain (admitting only short piggybacks that fit inside remaining in-flight time), cold queues are elected by starvation guard + prefill/decode amortization + batch fill + aging score, and up to `max_concurrency` waiting requests cohort-admit together into L2 continuous batching. Any idle loaded model sleeps after `--idle-timeout` (default `10m`, or `off` to keep resident), releasing Metal memory (and spilling live prefix leaves to the SSD cold tier) until the next matching request wakes it on demand.

## Background Service (`genie start` / `ps` / `logs` / `stop`)

Genie includes built-in macOS `launchd` LaunchAgent management under the per-user label `ai.gpustack.genie` (`~/Library/LaunchAgents/ai.gpustack.genie.plist`):

```sh
# Install and start in the background with auto-start on login (accepts all `genie serve` flags and GENIE_* env vars):
genie start --model-hf gpustack/Qwen3.8-27B-Coder390-MLX-5bit-dynamic --port 8000

# Inspect running or registered Genie launchd services:
genie ps

# Show recent logs (default: last 1h, level: info) or stream live from Apple Unified Logging:
genie logs
genie logs -f
genie logs --last 15m -f
genie logs --domain scheduler,cache
genie logs --model qwen4 --level debug -f
genie logs --level warn
genie logs --level error -f

# Stop, unload, and remove the LaunchAgent (exits cleanly if nothing is running):
genie stop
```

- `genie start` validates all `genie serve` flags up front, resolves relative local paths (`--model`, `--speculative`, `--draft-model`, `--prefix-cache-cold-dir`, `--control-socket`, `--registry`) to absolute paths, captures active `GENIE_*` / `HF_*` / proxy environment variables into the plist, sets `RunAtLoad = true` (auto-start on login), `ProcessType = Interactive`, and `GENIE_LOG_SINK=oslog` so the background service downloads any uncached Hugging Face model in the background and forwards structured events into Apple Unified Logging (`subsystem == "ai.gpustack.genie"`, per-domain categories `server`, `scheduler`, `hub`, `engine`, `cache`, `speculative`, `metal`) filtered by `--log-level` / `GENIE_LOG_LEVEL` (default: `info`). It also idempotently installs shell tab completion for `$SHELL` (`zsh` / `bash`) unless `--no-completion` or `GENIE_NO_SHELL_COMPLETION=1` is set. Foreground `genie serve` mirrors its terminal output into the same Unified Logging stream unless `GENIE_LOG_SINK=stderr` is set. Error lines and pre-startup crashes are also mirrored to `~/Library/Logs/genie/genie.err.log` (which stays 0 bytes during healthy operation).
- `genie logs [-f|--follow] [--last <duration>] [--level <error|warn|info|debug>] [-d|--domain <name,...>] [-m|--model <name,...>]` queries or streams macOS Apple Unified Logging via `/usr/bin/log --style ndjson` for `subsystem == "ai.gpustack.genie"`, covering both background `genie start` services and foreground `genie serve` sessions (set `GENIE_LOG_SINK=stderr` to opt out of Unified Logging for foreground `genie serve`). It strips system banner headers and process prefixes, filters by `--level` (default: `info`), `--domain` (`server`, `scheduler`, `hub`, `engine`, `cache`, `speculative`, `metal`), and `--model`, and prints aligned lines formatted as `YYYY-MM-DD HH:MM:SS.mmm [LEVEL] [domain] [model=<name>] <message>` (logs are also visible in Console.app).
- `genie stop` gracefully terminates and unloads `ai.gpustack.genie` via `launchctl bootout`, removes the plist so it does not restart on login, and stops any standalone foreground `genie serve` processes. When no service is running, it exits with status `0`.
- `genie ps [-w|--watch]` shows the live `htop`-style status dashboard covering both `launchd` LaunchAgents and foreground `genie serve` processes alongside CPU/GPU/UMA and cold-tier cache metrics.

## `genie serve`

Start the OpenAI- and Anthropic-compatible HTTP server empty (for dynamic `genie attach`) or with a preloaded quantized model directory or Hugging Face Hub repository:

```sh
genie serve [options]
genie serve --model <directory-or-gguf> [--ple <engram-or-ple.gguf>] [--mmproj <mmproj.gguf> | --no-vision] [options]
genie serve --model-hf <owner/repo[:variant][/subdir][@rev]> [options]
```

`--model-hf` and `--speculative-hf` download files into the standard Hugging Face Hub cache (`$HF_HUB_CACHE`, `$HF_HOME/hub`, or `~/.cache/huggingface/hub`) via `hf-hub` (with Xet chunk-deduplicated transfer), sharing cached blobs and snapshots with `hf`, `mlx-lm`, `mlx-vlm`, and `transformers`. When `/<subdir>` is specified, only files under that subdirectory are downloaded. Standard Hugging Face environment variables (`HF_TOKEN`, `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT`, `HF_HUB_OFFLINE`) and `~/.cache/huggingface/token` are honored automatically.

For GGUF-only Hugging Face repositories, `--model-hf <owner>/<repo>[:<variant>][/<subdir>][@<revision>]` resolves variants natively from the repository file tree across `plan`, `model pull`, `generate`, `serve`, `start`, and `attach`:

- **Single-variant repos** (for example `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF`) auto-select their sole quant variant without `:variant`.
- **Multi-variant repos** (subdirectory-per-quant such as `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_XXS`, or flat multi-quant such as `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF:IQ1_S`) download only that variant's split shards plus compatible root PLE/Engram and `mmproj` files.
- **Ambiguous or unknown variants** fail fast with `0 B` downloaded, printing every selectable `:VARIANT` and its total size in GiB.

`<directory-or-gguf>` must be either:

- a Genie-converted layout (`index.json`, `config.json`, `tokenizer.json`, and the affine 4-bit group-64 shards it names),
- an `mlx-community` affine 4-bit (`group_size = 64`) directory (`model.safetensors.index.json` or `model.safetensors` with `quantization` in `config.json`, `tokenizer.json`), or
- a GGUF v3 backbone shard file (`.gguf`, auto-discovering sibling `-NNNNN-of-NNNNN.gguf` split shards and a single sibling/parent PLE-only `per_layer_token_embd.weight` shard) or a directory holding one unambiguous GGUF build (multiple coexisting builds fail fast with a candidate list).

If `chat_template.jinja` is absent, `genie serve` falls back to `chat_template` in `tokenizer_config.json`, embedded GGUF `tokenizer.ggml.*` metadata, and then to the built-in Qwen3.5 ChatML template.

### Server Flags

All byte-size flags (`--kv-pool-bytes`, `--prefix-cache-hot-bytes`, `--prefix-cache-peak-headroom`, `--prefix-cache-session-cap`, `--prefix-cache-disk-quota`) accept either raw integer bytes or binary suffixes (`k`/`kb`/`kib`, `m`/`mb`/`mib`, `g`/`gb`/`gib`, `t`/`tb`/`tib`, case-insensitive, e.g., `4g`, `512m`). `--context` also accepts `k`/`m` token suffixes (e.g., `128k` = `131072`, `256k` = `262144`).

| Flag | Default | Description |
| --- | --- | --- |
| `--model <dir-or-gguf>` | optional (empty boot when omitted) | Local model directory or `.gguf` backbone shard file preloaded at startup (auto-discovers split shards and sibling/parent PLE; mutually exclusive with `--model-hf`) |
| `--gguf-shard <path>` / `--ple <path>` | auto-discovered if unambiguous | Repeatable auxiliary GGUF shard (`--ple` is an alias for `--gguf-shard`; env: `GENIE_GGUF_SHARDS` colon/comma-separated, `GENIE_PLE` single path; canonicalized by `genie start` / `genie attach`) |
| `--mmproj <path>` | header-verified auto-discovery (`BF16 > Q8_0`) | Explicit multimodal vision projector GGUF file (`deepseek41v` `BF16`/`Q8_0` or `qwen3vl_merger` `BF16`; env: `GENIE_MMPROJ`; mutually exclusive with `--no-vision`; canonicalized by `genie start` / `genie attach`) |
| `--no-vision` | off | Disable multimodal vision projector loading and auto-discovery for zero vision UMA overhead (`env: GENIE_NO_VISION=1`; mutually exclusive with `--mmproj`) |
| `--model-hf <owner/repo[:variant][/subdir][@rev]>` | optional (empty boot when omitted) | Download/reuse a SafeTensors or GGUF model (with optional `:variant` or `/subdir`) from Hugging Face Hub in the standard HF cache (env: `GENIE_MODEL_HF`; mutually exclusive with `--model`) |
| `--served-model-name <name>` | `genie` | Model identifier advertised by `/v1/models` and matched on OpenAI and Anthropic requests (env: `GENIE_SERVED_MODEL_NAME`) |
| `--host <addr>` | `0.0.0.0` | Bind address |
| `--port <n>` | `8000` | Bind port |
| `--control-socket <path>` | `~/.cache/genie/control.sock` | Owner-only (`0600`) Unix Domain Socket path for `genie attach`, `genie detach`, and `genie ps` (env: `GENIE_CONTROL_SOCKET`) |
| `--registry <path>` | `~/.cache/genie/attached-models.json` | Persistent JSON registry storing attached model specs restored in `sleeping` state across restarts (env: `GENIE_REGISTRY`) |
| `--idle-timeout <dur\|off>` | `10m` | Sleep any idle loaded model after this duration (`10m`, `300s`, `off`; env: `GENIE_IDLE_TIMEOUT`) |
| `--max-loaded-models <n\|auto>` | `1` | Maximum models resident in Metal memory simultaneously (`1` by default, or `2`/`auto` for UMA-budgeted co-residency; caps default-lazy MoE expert pools to `min(B_safe, B_anon_ceil) / N_eff` when `>= 2`; env: `GENIE_MAX_LOADED_MODELS`) |
| `--context <n\|auto>` | `auto` (UMA-aware, 1024-aligned) | Token cache capacity (`>= 1`, supports `k`/`m` suffix like `128k`, `256k`) or `auto` to size automatically from unified memory headroom and model weights (targeting up to `256k` for generative models and `64k` for decision models, bounded by `max_position_embeddings`) |
| `--kv-format <fmt>` | `bf16` | Full-attention KV cache precision: `bf16` (default), `int8` (halves KV memory and long-prompt read bandwidth), `hqk4v3` (lossy folded-Hadamard `K4/V3` compressed global KV — `4.41×`–`4.49×` smaller than `bf16`, `2.28×` smaller than `int8`; supported on `muse_glimmer` and `qwen3_5` with `head_dim ∈ {128, 256}`, opt-in or Tier-4 UMA auto fallback under tight memory), or `fp32` (reference). Live Gated DeltaNet states always stay `fp32` |
| `--cached-state-format <fmt>` | follows `--kv-format` (`int8` when `--kv-format` is `int8` or `hqk4v3` on hybrid GDN models, `exact` otherwise) | Prefix-cache Gated DeltaNet recurrent snapshot format: `exact` (`bf16`) or `int8` (block-32 `int8` + `bf16` scale). Explicitly passing this flag always overrides the derived default |
| `--activation-format <fmt>` | `bf16` | Prefill intermediate activation precision: `bf16` (default: BF16 MLP intermediates + fused SwiGLU + shared half-activation conversion), `int8` (Metal 4 W4A8 activation path on Apple10+), or `fp32` (strict FP32 reference). Residual stream, RMSNorm reductions, and GDN states always stay `fp32` |
| `--kv-pool-bytes <size>` | auto-sized | Explicit ceiling for the unified Metal physical KV page pool (`>= 1`; raw bytes or `k`/`m`/`g`/`t` suffix) |
| `--concurrency <n>` | `8` | Maximum concurrent active and prefilling requests (`>= 1`, default `8`); waiting queue capacity scales automatically (`max(16, concurrency * 4)`) |
| `--log-level <level>` | `info` | Server log verbosity: `error`, `warn`, `info` (default), or `debug` (env: `GENIE_LOG_LEVEL`). Controls both foreground `genie serve` startup/diagnostic verbosity and background `genie start` Apple Unified Logging emission (`error` → `OS_LOG_TYPE_ERROR`, `warn`/`info` → persisted `OS_LOG_TYPE_DEFAULT`, `debug` → `OS_LOG_TYPE_DEBUG`) |
| `--no-ane-accelerate` | off | Disable the startup-calibrated Neural Engine prefill lane (Apple9+ auto-calibrated on dense Q4G64 models; pure GPU on Apple7/8 and sparse-MoE); see [Neural Engine Prefill](#neural-engine-prefill) |
| `--no-expert-streaming` | off | Sole opt-out from Context-First Default-Lazy NVMe MoE expert streaming across `inkling2_loop`, `hy_v4_flash`, `clover_moe`, `qwen4_moe` (`Clef-2`), `minicpm5_moe`, and `mistral_large5`; eagerly loads all routed experts into UMA (`GENIE_NO_EXPERT_STREAMING=1`; cannot be combined with `GENIE_EXPERT_CACHE_BYTES`) |
| `--no-async-schedule` | off | Disable asynchronous CPU/GPU/ANE pipeline scheduling across all overlap paths (1-step GPU lookahead double-buffered decode, ANE FFN co-prefill, background mid-GDN checkpoint assembly, background visual preprocessing / ViT tower prefetch, `Hy4-flash` background `EngramPrefetcher` workers, and mid-forward non-blocking command-buffer splits) and fall back to strict synchronous step-by-step execution (`GENIE_NO_ASYNC_SCHEDULE=1`) |
| `--no-private-image-urls` | off | Reject remote `http(s)://` image URLs resolving to loopback, private, link-local, CGNAT, or cloud-metadata IP addresses (with IP pinning and per-hop redirect validation) across `/v1/chat/completions`, `/v1/messages`, `/v1/responses`, and `/v1/systemone` (`GENIE_NO_PRIVATE_IMAGE_URLS=1`) |
| `--max-images <n>` | `16` | Maximum images admitted per request (`>= 1`, env: `GENIE_MAX_IMAGES`). Configurable (e.g., `--max-images 32`) and synchronized across vision planning, server validation, engine dispatch, and `--context` visual token budgets |
| `--max-audio-bytes <size>` | `100m` (`100 MiB`) | Maximum multipart upload body size for `/v1/audio/*` (bytes or `k`/`m`/`g`/`t` suffix, env: `GENIE_MAX_AUDIO_BYTES`) |
| `--no-generation-config` | off | Skip the model's `generation_config.json` and use neutral sampling defaults |

#### Flag Relationships & Local Desktop Tuning

Most local users only need a few coupled knobs; everything else is auto-sized at startup:

- **`--kv-format` ↔ `--cached-state-format` ↔ `--context`**: Setting `--kv-format int8` halves full-attention KV memory (`64 KiB` → `32 KiB/tok` on `Qwen3.8-27B`; `4.0 GiB` at `128k`, `8.0 GiB` at `256k`) and automatically selects `--cached-state-format int8` on hybrid GDN models to halve Gated DeltaNet prefix snapshots (`~81 MiB` → `~40 MiB` per checkpoint). Setting `--kv-format hqk4v3` on supported architectures (`muse_glimmer` and `qwen3_5` with `head_dim ∈ {128, 256}`) compresses global KV by `4.41×` (`head_dim = 128`, `116 B/token/head`) to `4.49×` (`head_dim = 256`, `228 B/token/head`) vs `bf16` (`2.28×` vs `int8` — e.g., `~14.25 KiB/tok` or `~1.78 GiB` at `128k` on `Qwen3.8-27B`), similarly derives `--cached-state-format int8` on hybrid GDN models (`qwen3_5`), preserves `muse_glimmer` SWA-2048 ring snapshots untouched, and shrinks both UMA KV pages and `ColdTier` SSD prefix snapshots.
- **`--concurrency` ↔ GDN state memory**: Each concurrent slot reserves live `fp32` recurrent state on hybrid GDN models. For single-user coding agents, `--concurrency 2` frees unused slot reservations for desktop apps and prefix cache.
- **`--prefix-cache-cold-dir` ↔ `--prefix-cache-disk-quota`**: In `genie serve` and `genie start`, the SSD Cold Tier is **on by default across all supported architectures (`qwen3_5`, `inkling2_loop`, `hy_v4_flash`, `qwen4_moe`, `minicpm5_moe`, `clover_moe`, `muse_glimmer`, `mistral_large5`)** at `~/.cache/genie/prefix-cache` with an `8g` per-model quota (override per model via `--prefix-cache-disk-quota`, or pass `--no-prefix-cache-cold` to keep prefix caching in memory only). Each `(model, weights, layout, salt)` identity is automatically stored under its own digest subdirectory inside `--prefix-cache-cold-dir`, so disk accounting, eviction, and restart recovery only affect that model configuration's cache. If you intentionally run two instances of the **exact same** model/layout/salt concurrently, give each a distinct `--prefix-cache-salt` or `--prefix-cache-cold-dir` (or pass `--no-prefix-cache-cold`).
- **`--concurrency` ↔ Long-Context Memory Headroom**: `genie serve` defaults to `--concurrency 8`. Idle slots add negligible GPU compute overhead, but startup reserves per-slot GDN/SWA/lookup/capture buffers and memory-gate headroom proportional to `--concurrency`. On long-context (`96k`–`128k`) or tight-UMA Macs (16–64 GiB) running only 1–2 simultaneous agents, lower `--concurrency` (e.g. `--concurrency 1` or `2`) to expand `--context auto` and the adaptive hot prefix cache budget while reducing macOS memory pressure.
- **`--temperature` ↔ Speculative Decoding**: Checkpoints that ship `temperature: 1.0` reduce DFlash2 acceptance rate and force full sampling; `--temperature 0.6 --top-p 0.95 --top-k 20` stabilizes code output and improves decode speed.
- **Local macOS desktop rule of thumb** (minimum recommended: **16 GiB UMA**; coding agents benefit from `96k`–`128k` context to avoid frequent compaction):
  - **16 GiB Mac**: `MiniCPM5-15B-A2.5B` or `Inkling-2-Mini` 4-bit via default-lazy streamed MoE (`--kv-format int8 --context 96k --concurrency 1`; optional `GENIE_EXPERT_CACHE_BYTES=4g`).
  - **24–32 GiB Mac**: `Qwen4-35B-A3B` 4-bit, `Clef-2` 4-bit, `Clover-35B-A3B-Preview` `4bit-dynamic` (native self-speculative decoding), or `Inkling-2-Mini` 4-bit via Context-First Default-Lazy MoE streaming (sizes context & KV precision first without manual cache caps); on 32 GiB Macs, `Qwen3.8-27B` 4-bit also fits at `--context 96k --kv-format int8 --concurrency 1`.
  - **48–64 GiB Mac**: `Qwen4-35B-A3B` 4-bit, `Clef-2` 4-bit, `Clover-35B-A3B-Preview` `4bit-dynamic` / `5bit-dynamic`, or `Qwen3.8-27B` 4-bit (single-model MoE pools promote in-place via Identity-Slot Mode to `FullResident`; `--max-loaded-models 2` co-resides two MoE models such as `Qwen4` + `Clef-2` cleanly; 64 GiB Macs also run `Hy4-Flash` via default-lazy MoE streaming).
  - **96–128 GiB Mac**: `Qwen3.8-27B` 5-bit at `--kv-format int8 --context 256k --concurrency 4`, or `Hy4-Flash` at `--context 128k`.
  - **192–512 GiB Mac**: `Hy4-Flash` full resident at `--kv-format int8 --context 256k --concurrency 4`.

Optimal per-chip kernels (including fused decode MLP and paired decode projections) are enabled automatically by hardware routing.

### Launch Sampling Overrides

Precedence per field is: **request > launch override > `generation_config.json` > neutral default**. `banned_tokens` is the union of request and launch overrides.

| Flag | Neutral default |
| --- | --- |
| `--temperature <f>` | `1.0` |
| `--top-k <n>` | `0` (disabled) |
| `--top-p <f>` | `1.0` |
| `--min-p <f>` | `0.0` |
| `--repetition-penalty <f>` | `1.0` |
| `--presence-penalty <f>` | `0.0` |
| `--frequency-penalty <f>` | `0.0` |
| `--suffix-repetition-length <n>` | unbounded (full request history) |
| `--banned-tokens <id,id,...>` | empty |

#### Preventing Overthinking & Repetitive Reasoning Loops

Reasoning and thinking models can occasionally enter repetitive self-second-guessing ("overthinking") loops on long multi-turn coding-agent tasks, re-verifying the same branch or repeating phrasing inside `<think>...</think>` until hitting `max_tokens`. Configuring mild **sliding-window penalties** at launch/attach time breaks these loops cleanly without degrading long-context recall:

- `--presence-penalty <f>` (e.g. `0.2`): applies a flat logit deduction once to every token that appeared inside the recent window, discouraging the model from cycling back to the same reasoning phrases.
- `--frequency-penalty <f>` (e.g. `0.15`): scales the logit deduction proportionally to each token's repeat count in the window, quickly damping runaway phrase loops.
- `--suffix-repetition-length <n>` (e.g. `256` or `512`): bounds penalty tracking to only the trailing `n` tokens instead of the full prompt + history, so symbols, file paths, and identifiers from earlier turns remain unpenalized during code generation.
- For hard reasoning caps per request, combine launch penalties with request-level thinking budgets (`chat_template_kwargs.thinking_budget` on OpenAI endpoints or `thinking.budget_tokens` on Anthropic `/v1/messages`).

```sh
# Example: attach or replace a reasoning model with bounded anti-overthinking penalties
genie attach --served-model-name qwen4 \
  --model-hf gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic \
  --kv-format int8 \
  --presence-penalty 0.2 \
  --frequency-penalty 0.15 \
  --suffix-repetition-length 256 \
  --replace
```

To inspect an existing attached model's active launch flags and add or adjust penalties, run `genie ps --args <model>`, edit the flags, and re-run the printed `--replace` command.

### Speculative Decoding Flags

When `<model>/speculator/config.json` (DFlash2) or `<model>/dfly/config.json` (`hy_v4_flash` bundled `DFly2`) exists inside the model directory, `genie serve` automatically attempts to load it (unless `--no-speculative` is passed) and logs a warning while falling back to baseline decode if loading fails or does not fit device memory. Passing an explicit `--speculative <directory>` overrides auto-discovery and fails fast on invalid paths. Both unquantized `DFlash2-BF16` checkpoints (selectively quantized on load to `Q4G64` with `*_conv`, `candidate_selector`, and norms preserved in `BF16`), `DFlash2-FP8` checkpoints, and bundled `DFly2` checkpoints are supported directly. Passing `--speculative-auto`, `--speculative-min-proposals`, or `--speculative-max-proposals` without an explicit or auto-discovered drafter is rejected; `--speculative-lookup-window` and `--no-speculative-lookup` work with both explicit and auto-discovered drafters (and are rejected only when combined with `--no-speculative`).

For **`clover_moe`** (`Diffuspace/Clover-35B-A3B-Preview`, Block-Diffusion Hybrid BD-GDN + Full GQA Sparse MoE: `40` layers = `30` BD-GDN + `10` Full GQA, `E=256` top-8 + `1` shared expert, `128K` (`131,072`) native context, text-only; ~19 GiB `4bit-dynamic` / ~23 GiB `5bit-dynamic` / ~35 GiB `8bit-dynamic`; min 24 GiB UMA NVMe-streamed, 32–48 GiB+ recommended, 64 GiB+ for `5bit-dynamic` & long context), Genie runs **native self-speculative decoding** with zero external drafter required (passing `--speculative` / `--speculative-hf` on `clover_moe` is rejected):

- **16-token block preview & verify**: runs BD-GDN local-memory preview (`width = 16` max) with `moe_block_coreset` (`top_p = 0.9`) followed by causal verification.
- **Acceptance, expert budget & penalties**: defaults to `entropy` acceptance with `e = 8` verifier experts (`GENIE_CLOVER_ACCEPTANCE=entropy`, `GENIE_CLOVER_VERIFY_EXPERTS=8`) and response-only penalties (`GENIE_CLOVER_PENALTIES=on`); opt-in lossless `exact` acceptance (`GENIE_CLOVER_ACCEPTANCE=exact`) and `e = 6` verifier expert budget (`GENIE_CLOVER_VERIFY_EXPERTS=6`) are configurable via environment variables.
- **Roofline concurrency auto-width `W*(c)`**: automatically keeps single-stream decode (`c = 1`) at `W = 16` and switches concurrent decode (`c >= 4`) to batched autoregressive decode (`width = 1`) unless `--speculative-max-proposals <n>` explicitly pins the width (`2..=16`). Pass `--no-speculative` to force causal AR (`width = 1`) across all concurrencies.

For **`mistral_large5`** (`mistralai/NemoChonk-Nano-95B-A7B-Preview`), Genie resolves speculation across `DFlash2` (`--speculative` / `--speculative-hf` or auto-discovered `<model>/speculator/`), automatic fallback to built-in **native 3-token MoE-MTP** (`mtp.layers.0`, tunable via `--speculative-max-proposals 1..3`), and `LookupOnly` (`--speculative-lookup-window`) without requiring an external drafter (and `--no-speculative` disables all speculative paths). In `tools/bench`, pass `--genie-spec-method mtp` to benchmark native MoE-MTP explicitly against `dflash2` or `inferrax`.

For **`deepseek41`** (`DeepSeek-V4.1-Flash-1214` GGUF checkpoints), Genie natively supports **DSpark** GGUF speculative drafters (`dspark-*.gguf`, `general.architecture = "dflash"`, zero-copy `MAP_PRIVATE` `MXFP4` routed experts + `BF16` shared/dense layers, sharing the backbone's `token_embd` and `output.weight`):

- **Two-tier header-verified auto-discovery**: Scans the backbone shard directory first and falls back to the immediate parent directory only when the backbone directory contains zero compatible candidates. Multiple compatible candidates in the same tier fail open with an info log advising explicit `--speculative <path.gguf>`. Passing `--speculative <path.gguf>` (or alias `--draft-model <path.gguf>`) overrides auto-discovery and fails fast on invalid or incompatible drafters; `--no-speculative` disables auto-discovery completely. `--speculative-hf` remains safetensors-only and rejects GGUF-only drafter repos.
- **Physical UMA auto-admission gate**: Auto-discovered DSpark is skipped (with an explicit startup log reason and reflected in `genie plan`) if loading its resident bytes would fail `plan_moe_residency` eligibility (shrinking `MoeSlotPool` below `moe_min_bytes` / the 60% host-RAM ceiling, or exceeding the recommended working set under `--no-expert-streaming`). Set `GENIE_SPEC_FORCE=1` to bypass the UMA fit gate for measurements.
- **Lossless verification & ColdTier v1/v2 compatibility**: Uses `sampling::verify_match` for mathematically lossless speculative decoding across both deterministic (`temperature = 0`) and stochastic (`temperature > 0` with `top_k`/`top_p`/`min_p`/penalties) requests, while preserving existing `DSV4SNAP` ColdTier prefix caches (embedding an optional fingerprint-verified `384 KiB` DSpark SWA ring in v2 records without invalidating existing v1 caches or `weights_key` namespaces).

| Flag | Default | Description |
| --- | --- | --- |
| `--speculative <dir-or-gguf>` / `--draft-model <dir-or-gguf>` | `<model>/speculator/`, `<model>/dfly/`, or compatible sibling `dspark-*.gguf` if present | Explicit local drafter checkpoint directory or DSpark `.gguf` file (`--draft-model` is an alias for `--speculative`); loads when it fits device memory alongside the target (mutually exclusive with `--speculative-hf`; rejected on `clover_moe`) |
| `--speculative-hf <owner/repo[/subdir][@rev]>` | unset | Download/reuse a safetensors drafter from Hugging Face Hub in the standard HF cache (env: `GENIE_SPECULATIVE_HF`; mutually exclusive with `--speculative` and `--no-speculative`; rejected on `clover_moe` and GGUF-only models) |
| `--no-speculative` | off | Disable `<model>/speculator/`, `<model>/dfly/`, and `dspark-*.gguf` auto-discovery, or disable native self-speculative decoding on `clover_moe` (forces causal AR `width = 1`) |
| `--speculative-auto` | off (forced when drafter active) | Run bounded `Baseline -> Probe -> Decide` per-request policy instead of forcing speculation on every request |
| `--speculative-min-proposals <n>` | `1` | Minimum proposals a walk must yield before keeping its block (`>= 1`) |
| `--speculative-max-proposals <n>` | auto (Roofline + online acceptance) | Upper bound on draft proposals verified per round (`>= min`; omit for automatic Roofline-calibrated tree sizing or Clover `W*(c)` auto-width; explicit values clamp to hardware tree cap `15`, linear-chain `block_size - 1`, or `2..=16` on `clover_moe`) |
| `--speculative-lookup-window <n\|k>` | `131072` (`128k`) | Trailing-window suffix automaton (SAM) lookup capacity in tokens (`0` disables lookup; accepts `k`/`m` suffixes like `32k`, `64k`, `128k`; env: `GENIE_SPECULATIVE_LOOKUP_WINDOW`; deducted from `--context auto` UMA headroom) |
| `--no-speculative-lookup` | off | Disable suffix automaton prompt-lookup completely (equivalent to `--speculative-lookup-window 0` with zero SAM allocation; env: `GENIE_NO_SPECULATIVE_LOOKUP=1`; conflicts with non-zero `--speculative-lookup-window`) |
| `--speculative-confidence <f>` | unset (ungated) | Stop the draft walk early below this confidence |

### Hot Prefix Cache Flags

The hot prefix cache and SSD cold tier are **ON by default** in `genie serve` and `genie start` (disable both with `--no-prefix-cache`, or disable only the SSD cold tier with `--no-prefix-cache-cold`). Full-attention KV pages live in a unified Metal `MTLStorageModeShared` physical page pool (`KvPagePool`), so radix prefix hits attach existing GPU page handles directly into the request's page table with zero KV byte copies, and waiting bursts use Longest Prefix Match (LPM) scheduling with a bounded starvation guard.

By default `genie serve` uses adaptive agent-coding defaults (`page_size=32`, `hot_bytes` and `peak_headroom` sized to 25% of remaining UMA headroom clamped to `[1 GiB, 16 GiB]`, `ttl=30m`, `session_cap=hot_bytes+peak_headroom`, `salt="genie"`, `cold_dir=~/.cache/genie/prefix-cache/<id>`, `disk_quota=8g` per `(model, weights, layout, salt)` identity). Every value flag remains individually overridable (combining `--no-prefix-cache` with any `--prefix-cache-*` flag is rejected; if running two concurrent instances of the exact same model/layout/salt, pass a distinct `--prefix-cache-salt` or `--prefix-cache-cold-dir`, or `--no-prefix-cache-cold`):

| Flag | Default | Description |
| --- | --- | --- |
| `--no-prefix-cache` | off (cache enabled) | Disable zero-copy radix prefix reuse (both hot and cold tiers) and LPM request scheduling |
| `--no-prefix-cache-cold` | off (cold tier enabled in `serve`/`start`) | Disable the default Cold Tier SSD store while keeping the in-memory hot prefix cache active |
| `--prefix-cache-page-size <n>` | `32` | Tokens per physical KV page (`>= 1`) |
| `--prefix-cache-hot-bytes <size>` | 25% remaining UMA (`1–16 GiB`) | Ceiling for retained hot pages (raw bytes or `k`/`m`/`g`/`t` suffix, e.g., `4g`) |
| `--prefix-cache-ttl <duration>` | `30m` (`1800000ms`) | How long a page survives untouched (milliseconds or `ms`/`s`/`m`/`h` suffix, e.g., `30m`, `2h`) |
| `--prefix-cache-peak-headroom <size>` | matches adaptive `hot-bytes` | Transient bytes admitted above `hot-bytes` (raw bytes or `k`/`m`/`g`/`t` suffix) |
| `--prefix-cache-session-cap <size>` | `hot-bytes + peak-headroom` | Per-session admission ceiling (raw bytes or `k`/`m`/`g`/`t` suffix) |
| `--prefix-cache-salt <text>` | `"genie"` | Non-empty namespace salt |
| `--prefix-cache-cold-dir <path>` | `~/.cache/genie/prefix-cache` (`serve`/`start`) | Cold Tier SSD directory for persisting evicted prefixes across restarts (automatically falls back to hot-only if the default path is unavailable) |
| `--prefix-cache-disk-quota <size>` | `8 GiB` (`8g`) | Disk ceiling per model for the Cold Tier SSD store (`>= 1`; raw bytes or `k`/`m`/`g`/`t` suffix) |

### Environment Variables

Every CLI option for `genie generate` and `genie serve` (except repeatable, order-sensitive `--image` and `--frames`) accepts an equivalent `GENIE_<OPTION>` environment variable mapped 1:1 from its flag name (`--a-b` → `GENIE_A_B`, for example `--model` → `GENIE_MODEL`, `--kv-format` → `GENIE_KV_FORMAT`, `--no-prefix-cache` → `GENIE_NO_PREFIX_CACHE=1`, `--concurrency` → `GENIE_CONCURRENCY=4`). Explicit CLI arguments always override environment variables, which in turn override defaults. Boolean flags accept `1`/`true`/`on`/`yes` and `0`/`false`/`off`/`no` (case-insensitive).

Non-CLI runtime environment variables are grouped by domain:

| Domain | Variable | Effect |
| --- | --- | --- |
| `CACHE` | `GENIE_CACHE_DIR=<path>` | Override the cache directory (defaults to `$XDG_CACHE_HOME/genie` or `$HOME/.cache/genie`) |
| `METAL` | `AGX_RELAX_CDM_CTXSTORE_TIMEOUT=<0\|1>` | Relax the Apple Silicon AGX compute context-store watchdog timeout for long-context prefill kernels. Genie defaults this to `1` internally before initializing Metal unless already set by the user (set `AGX_RELAX_CDM_CTXSTORE_TIMEOUT=0` to disable) |
| `MOE` | `GENIE_EXPERT_CACHE_BYTES=<size>` | Explicit byte cap (`4G`, `3500M`, `900MiB`, or raw bytes; all suffixes `K`/`KB`/`KiB`, `M`/`MB`/`MiB`, `G`/`GB`/`GiB`, `T`/`TB`/`TiB` use binary multiples of 1024) on routed MoE expert slot pools + shared staging across `inkling2_loop`, `hy_v4_flash`, `clover_moe`, `qwen4_moe` (`Clef-2`), `minicpm5_moe`, and `mistral_large5` (cannot be combined with `--no-expert-streaming`); use this to pin two large MoE models simultaneously inside host UMA without eviction under `--max-loaded-models >= 2` |
| `MOE` | `GENIE_MOE_PREFILL_LOOKAHEAD=1` | Diagnostic opt-in toggle enabling speculative `L -> L+1` prefill post-norm/post-mHC router lookahead NVMe prefetch during streamed MoE prefill chunks (default off after Apple M5 Max A/B measurement showed `-6.3%` to `-28.0%` regression across `4G`–`Auto` tiers) |
| `MOE` | `GENIE_MOE_STREAM_STATS=1` | Print per-forward and summary streamed-MoE hit/miss, wave, fence, staging-drain, and NVMe I/O statistics to stderr (`hy_v4_flash`) |
| `IO` | `GENIE_IO_TRANSPORT=<mode>` | NVMe shard transport for streamed MoE experts: `auto` (default, prefers `MTLIOCommandQueue`), `metal`, or `pread` (`F_NOCACHE` + `F_RDAHEAD=0` fallback) |
| `ANE` | `GENIE_ANE_SHARE=<n>` | Units of intermediate channels the ANE prefill lane takes, in whole blocks of 512; unset takes the default share |
| `ANE` | `GENIE_ANE_FORCE=1` | Bypass the startup Roofline net-gain threshold and force ANE prefill calibration/enablement when eligible (`--no-ane-accelerate` still takes precedence) |
| `PREFILL` | `GENIE_CPU_COPREFILL=<0\|1>` | Override CPU AMX co-prefill assistance for eligible wide-GEMM dense prefill blocks (`1`/`true`/`on` or `0`/`false`/`off`) |
| `KERNEL` | `GENIE_KERNEL_DISABLE=<list>` | Comma-separated tokens (`fused_mlp`, `q4_decode_pair`, `gdn_decode_opt`, `skinny_qmm`, `multirow_attn`, `decode_batch`) to disable optional kernel or batched-decode paths for A/B benchmarks |
| `SPEC` | `GENIE_SPEC_FORCE=1` | Forces the drafter UMA memory-fit gate open for measurements (works with explicit `--speculative` / `GENIE_SPECULATIVE` and auto-discovered `dspark-*.gguf`) |
| `SPEC` | `GENIE_SPEC_TREE=<0\|1>` | Enable/disable branching speculative tree drafting and verification (`1` by default; `0`/`false`/`off`/`no` forces linear chains) |
| `SPEC` | `GENIE_SPEC_MAX_LANES=<n>` | Override maximum concurrent lanes verified per speculative batch cycle (`0` or `1` disables multi-lane speculative batching) |
| `SPEC` | `GENIE_DFLASH_FULL_VOCAB=1` | Force full-vocabulary scoring in DFlash2 instead of adaptive vocabulary subsetting |
| `SPEC` | `GENIE_INKLING_SPEC_TREE=<0\|1>` | Override branching speculative tree verification on `inkling2_loop` (`1` by default) |
| `SPEC` | `GENIE_INKLING_SPEC_MAX_PROPOSALS=<n>` | Override default single-lane max drafted proposals on `inkling2_loop` when `--speculative-max-proposals` is unset |
| `SPEC` | `GENIE_INKLING_SPEC_CUM_CONF=<f>` | Enable cumulative confidence gating (`> 0.0`) on `inkling2_loop` when `--speculative-confidence` is unset |
| `SPEC` | `GENIE_SPEC_STATS=1` | Print per-request speculative decoding acceptance (`tau`), draft, and verify timing summaries to stderr (`hy_v4_flash`) |
| `SPEC` | `GENIE_CLOVER_ACCEPTANCE=<entropy\|exact>` | Clover (`clover_moe`) self-speculative acceptance mode: `entropy` (default) or `exact` (lossless) |
| `SPEC` | `GENIE_CLOVER_VERIFY_EXPERTS=<n>` | Clover (`clover_moe`) verifier routed experts per token (`1..=num_experts`, e.g. `6` or `8`; default: `num_experts_per_tok` = `8`) |
| `SPEC` | `GENIE_CLOVER_PENALTIES=<on\|off>` | Clover (`clover_moe`) response-only penalties and linear ramps: `on` (default) or `off` |
| `TRACE` | `GENIE_TRACE_PROBE` | When set, prints `genie-server: ttft <ms\|none>, total <ms>`, KV pool summary, and engine group scheduling trace on `serve`, or prompt/logit diagnostics on `generate` |
| `TRACE` | `GENIE_TRACE_ATTRIBUTION=<spec>` | Write forward attribution records: `<path>` (single command buffer), `split:<path>` (family split), or `kernel:<path>` (per-kernel split) |
| `HF` | `HF_TOKEN`, `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT`, `HF_HUB_OFFLINE` | Standard Hugging Face Hub credentials, cache directory, mirror endpoint, and offline-mode settings used by `--model-hf` and `--speculative-hf` |

`SIGINT` and `SIGTERM` stop accepting new connections, cancel active generations at the next token boundary, and shut down within `15s`.

## HTTP API

`genie serve` exposes HTTP endpoints covering OpenAI Models & Chat Completions, Anthropic Models & Messages (Claude Code compatible), stateless OpenAI Responses (Codex CLI compatible), SystemOne / Jev / Clef single-pass structured decisions (`POST /v1/systemone`), and OpenAI-compatible Audio ASR & forced alignment (`POST /v1/audio/transcriptions`, `POST /v1/audio/alignments`). Generative models including `clover_moe` and `muse_glimmer` reuse `/v1/models`, `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, and `/v1/messages/count_tokens` with zero new HTTP routes (`clover_moe` is text-only and uses QwenXml `<think>` / `<tool_call>` streaming; `muse_glimmer` uses `<atem:...>` tool-call & recipient-channel parsing and supports `image_url`, `frame_sequence`, and MP4/MOV `video_url`). Maximum request body size is `1048576` bytes (`1 MiB`) on generative text/image endpoints (with a route-scoped `96 MiB` limit for video-bearing requests carrying up to `64 MiB` compressed MP4/QuickTime payloads), `33554432` bytes (`32 MiB`) on `/v1/systemone` (to carry inline base64 images), and `104857600` bytes (`100 MiB`, configurable via `--max-audio-bytes` / `GENIE_MAX_AUDIO_BYTES`) on `/v1/audio/*`. Requests execute via continuous batching up to `--concurrency` (default `8`) concurrent generations:

| Method | Path | Protocol |
| --- | --- | --- |
| `GET` | `/v1/models` | OpenAI & Anthropic Models API listing with startup `--context` limits, `kind`, and `capabilities` |
| `GET` | `/v1/models/{model_id}` | OpenAI & Anthropic single-model retrieval with startup `--context` limits, `kind`, and `capabilities` |
| `POST` | `/v1/chat/completions` | OpenAI Chat Completions (streaming & non-streaming, tools, thinking, visual parts) |
| `POST` | `/v1/messages` | Anthropic Messages API (Claude Code compatible: `system`, `tools`/`tool_use`/`tool_result`, `thinking`, `cache_control`, SSE streams) |
| `POST` | `/v1/messages/count_tokens` | Anthropic input token estimation |
| `POST` | `/v1/responses` | Stateless OpenAI Responses API (Codex CLI compatible: `instructions`, `input`, flat `tools`/`function_call`/`function_call_output`, `reasoning`, SSE streams) |
| `POST` | `/v1/systemone` | SystemOne / Jev / Clef single-pass calibrated `noul`, `choice`, and `score` decisions (text & inline base64 images) |
| `POST` | `/v1/audio/transcriptions` | OpenAI-compatible offline ASR transcription (`multipart/form-data`, `json`/`text`/`verbose_json`/`srt`/`vtt`, `10ms`/`80ms` timestamps) |
| `POST` | `/v1/audio/alignments` | Standalone encoder-only forced word alignment (`multipart/form-data`, skips decoder via early exit) |

### `GET /v1/models` & `GET /v1/models/{model_id}`

Aligned with both the OpenAI Models API and Anthropic Models API:

- `GET /v1/models` returns `{"object": "list", "data": [<model>...], "first_id": "<first>"|null, "last_id": "<last>"|null, "has_more": false}` covering zero, one, or many attached models (returning `"data": []` on an empty boot before `genie attach`).
- `GET /v1/models/{model_id}` returns `<model>` when `{model_id}` matches any attached model, or `404` (`model_not_found`, wrapped in Anthropic's `not_found_error` envelope when the `anthropic-version` header is present).
- Each model object reports `id`, `object` (`"model"`), `type` (`"model"`), `created` (Unix seconds), `created_at` (RFC-3339 UTC), `owned_by` (`"genie"`), `display_name`, `kind` (`"generation"`, `"decision"`, or `"transcription"`), `capabilities` (`["chat", "responses", "messages"]` for generation models; `["systemone"]` for decision models; `["audio_transcriptions", "audio_alignments"]` for transcription models), and the resolved startup `--context` via `context_length`, `max_model_len`, `max_input_tokens`, and `max_tokens`.

### `POST /v1/chat/completions`

Request validation ignores unknown extension fields and harmless metadata (such as `user`, `metadata`, `store`, `service_tier`, or `parallel_tool_calls`), while explicitly rejecting unimplemented output-contract fields (such as `response_format`, `logprobs`, `logit_bias`, or `n` other than `1`) with `400 unsupported_parameter`.

Accepted top-level fields:

- `model` (required): must match the served model ID from `/v1/models`.
- `messages` (required): non-empty array of message objects:
  - `system` / `user`: `role`, `content`.
  - `assistant`: `role`, `content` (may be `null` only when `tool_calls` is present), optional `tool_calls`, optional `reasoning_content`.
  - `tool`: `role`, `content`, required `tool_call_id` referencing an earlier assistant `tool_calls` entry.
  - `user` message `content` may be a string or an array of parts: `{"type": "text", "text": "..."}`, `{"type": "image_url", "image_url": {"url": "data:image/{jpeg|png|webp};base64,..." | "http(s)://...", "detail"?: "auto"|"low"|"high"}}`, `{"type": "frame_sequence", "frames": [{"seconds": <f64>, "image_url": {"url": "..."}}]}`, or (on `muse_glimmer`) `{"type": "video_url", "video_url": {"url": "data:video/{mp4|quicktime};base64,..." | "http(s)://..."}}` (decoded out-of-process via macOS `AVFoundation` in `genie __decode-video` with zero `ffmpeg` dependency, `64 MiB` input cap, route-scoped `96 MiB` request body limit, decompression-bomb pre-checks, and SSRF private-URL blocking enabled by default). Remote `http(s)://` image URLs (including Anthropic `image` `source.type: "url"` and OpenAI Responses `input_image`) are fetched at the HTTP boundary (JPEG/PNG/WebP, 20 MiB cap, 15 s timeout) before engine admission.
- Sampling and generation controls:
  - `temperature` (`0.0..=2.0`), `top_p` (`0.0..=1.0`), `top_k` (`0..=i32::MAX`), `min_p` (`0.0..=1.0`), `repetition_penalty` (finite and `> 0` as `f32`), `presence_penalty` (`-2.0..=2.0`), `frequency_penalty` (`-2.0..=2.0`).
  - `max_tokens` / `max_completion_tokens` (`1..=context`, defaults to `context`; conflicting explicit values return `400`), `stop` (string or up to `4` non-empty strings), `seed` (non-negative integer), `stream` (boolean, defaults to `false`), `stream_options` (`{"include_usage"?: bool}`), `ignore_eos` (boolean, defaults to `false`), `n` (`1` only).
  - `banned_tokens` (array of non-negative token IDs), `suffix_repetition_length` (non-negative integer).
- Tools and thinking controls:
  - `tools` (array of `{"type": "function", "function": {"name", "description"?, "parameters"?}}`).
  - `tool_choice` (`"none"`, `"auto"`, `"required"`, or `{"type": "function", "function": {"name": "..."}}`).
  - `enable_thinking` (boolean), `reasoning_effort` (`"none"`, `"minimal"`, `"low"`, `"medium"`, `"high"`, `"xhigh"`, `"max"`, plus `"no_think"` on `hy_v4_flash`, and numeric integers `1..=100` plus disable values `0` / `"0"` / `"off"` / `"none"` / `"no_think"` on `deepseek41`; `muse_glimmer` maps `low`/`medium`/`high`/`xhigh` to `Reasoning strength: {8, 32, 256, 512}.`), `thinking_budget` (non-negative integer; `0` disables thinking / closes immediately; on `muse_glimmer` closes an open `to=self` segment cleanly with `<|eom|><|start|>assistant to=user<|message|>`), `preserve_thinking` (boolean; `false` strips `reasoning_content` from prior assistant turns), and `chat_template_kwargs` (`{"enable_thinking"?: bool, "preserve_thinking"?: bool, "reasoning_effort"?: int|str}`; conflicting explicit values return `400`).

#### `Qwen3.8-Flash-Next` (`qwen4exp` GGUF + Split NVMe PLE + Vision `mmproj`) Notes

```sh
# Pull and serve directly from Hugging Face Hub (single-variant auto-select or explicit :variant)
genie serve --model-hf ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF --context 131072 --concurrency 2
genie serve --model-hf ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_XXS --context 131072 --concurrency 2

# Or serve a local 2-shard GGUF build (auto-discovers split-PLE Shard 2 and root mmproj; --ple / --no-vision override)
genie serve --served-model-name qwen3.8-flash-next \
  --model ./Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/Qwen3.8-Flash-Next-IQ1_M-00001-of-00002.gguf \
  --context 131072 --concurrency 2
```

- **Zero-copy Shard 1 + auto-discovered split-PLE Shard 2**: Shard 1 (`29.6–54.8 GB` across `Coder IQ1_M` and unpruned `IQ3_S`/`IQ3_XXS`/`IQ2_XS`) maps via `16 KiB` page-aligned `MAP_PRIVATE` zero-copy `mmap`, promoting fitting `Auto` GGUF builds directly to 100%-fit `FullResident` (guarded by `device.max_buffer_length()`) with zero anonymous `MoeSlotPool` duplication while keeping `RawSplit` NVMe MoE streaming active whenever `slots < num_experts`. Split Shard 2 (`per_layer_token_embd.weight`, `28.8 GB`, `IQ4_NL`) is automatically partitioned out of GPU UMA and streamed from NVMe SSD through a bounded compressed `90 B/row` host Clock-LRU with async read-ahead (overridable via `--ple <path.gguf>`).
- **Auto-discovered `qwen3vl_merger` vision (`mmproj`)**: Automatically discovers and verifies `mmproj-Qwen3.8-Flash-Next-BF16.gguf` (`clip.projector_type == "qwen3vl_merger"`, 27-layer ViT) in the shard or parent directory, showing the `+vision` badge in `genie model ls` and supporting static image inputs across OpenAI Chat Completions, OpenAI Responses, Anthropic Messages, and `genie generate --image`. Pass `--no-vision` for text-only startup with zero vision UMA overhead and isolated Cold Tier prefix namespaces.
- **Reasoning effort & XML tool calls**: Supports `ReasoningEffort::Medium` (`"medium"`) alongside `low`/`high`/`xhigh`/`off`, embedded GGUF Jinja chat templates, `<think>...</think>` reasoning blocks, and Qwen XML `<tool_call>` parsing.

#### `DeepSeek-V4.1-Flash` (`deepseek41` GGUF + NVMe Engram + Vision `mmproj`) Notes

```sh
# Serve sharded GGUF backbone + external NVMe IQ4_NL Engram + optional vision mmproj (BF16 or Q8_0)
genie serve --served-model-name deepseek-v4.1-flash \
  --model ./DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/IQ1_M/DeepSeek-V4.1-Flash-1214-IQ1_M-00001-of-00005.gguf \
  --ple ./DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf \
  --mmproj ./DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf \
  --context 131072 --concurrency 2
```

- **Zero-copy sharded GGUF + NVMe Engram**: Backbone shards bind once via `16 KiB` page-aligned `MAP_PRIVATE` zero-copy `mmap`, while `per_layer_token_embd.weight` (`IQ4_NL`) stays out of GPU UMA and streams via `QD = 16` per-worker-`fd` `F_NOCACHE` `pread` fronted by a bounded host Clock-LRU.
- **Optional `deepseek41v` multimodal vision (`BF16` / `Q8_0` `mmproj`)**: Supports single-image and multi-image static inputs across OpenAI Chat Completions, OpenAI Responses, Anthropic Messages, and `genie generate --image` (video / `--frames` inputs are rejected). When `--mmproj` (`GENIE_MMPROJ`) is omitted and `--no-vision` (`GENIE_NO_VISION`) is not set, Genie scans the backbone and parent directories for `mmproj*.gguf` files, verifies GGUF header metadata (`clip.projector_type == "deepseek41v"`, `projection_dim == hidden_size`, `{BF16, Q8_0}` tensors), and auto-selects highest precision (`BF16 > Q8_0`, breaking ties by file size). Pass `--mmproj <path>` to pin `Q8_0` (`~494 MiB`, saving `~433 MiB` UMA vs `BF16`'s `~927 MiB`), or pass `--no-vision` for text-only startup with zero vision UMA overhead.
- **Parallel DSML tool calls (`OutputFormat::DeepSeekV4`)**: Streams and parses `<think>...</think>` reasoning blocks and parallel `<｜DSML｜ calls>` / `<｜DSML｜ invoke name="...">` / `<｜DSML｜ parameter name="..." string="true|false">` tool calls across OpenAI Chat Completions, OpenAI Responses, and Anthropic Messages.
- **Numeric `reasoning_effort` (`1..=100`)**: Across OpenAI Chat Completions (`reasoning_effort`, `reasoning.effort`, `chat_template_kwargs.reasoning_effort`), OpenAI Responses (`reasoning.effort`), and Anthropic Messages (`output_config.effort`, `reasoning_effort`), `DeepSeekV4` accepts integers `1..=100` (JSON integer or numeric string, default `75`), disable values (`0`, `"0"`, `"off"`, `"none"`, `"no_think"`), and aliases (`"minimal"` / `"low"` → `25`, `"medium"` → `50`, `"high"` → `75`, `"xhigh"` → `90`, `"max"` → `100`), rejecting floats or out-of-range values with HTTP `400`.

#### `Muse-Glimmer-1.5-30B` (`muse_glimmer`) Notes

```sh
# Serve MLX dynamic checkpoint (auto-loads bundled BF16 DFlash2 speculator)
genie serve --model-hf gpustack/Muse-Glimmer-1.5-30B-MLX-4bit-dynamic

# Optimal coding-agent flags (split KV int8 + W4A8 prefill, 128K context, c = 2)
genie serve --model-hf gpustack/Muse-Glimmer-1.5-30B-MLX-4bit-dynamic \
  --kv-format int8 --activation-format auto --context 128k --concurrency 2

# Lowest-UMA / long-context flags (folded-Hadamard K4/V3 global KV + W4A8 prefill, 128K context, c = 2)
genie serve --model-hf gpustack/Muse-Glimmer-1.5-30B-MLX-4bit-dynamic \
  --kv-format hqk4v3 --activation-format auto --context 128k --concurrency 2
```

- **Split KV architecture**: `52`-layer dense backbone (`39` local SWA-2048 ring layers + `13` global NoPE paged layers in `KvPagePool`, `1M+` native context) with UMA + SSD Cold Tier prefix caching persisting paged global KV layers (`bf16`, `int8`, or `4.41×`-compressed `hqk4v3`) plus periodic/turn-boundary SWA-2048 ring snapshots.
- **Multimodal vision & video**: `50`-layer ViT-G/14 perception encoder supporting `image_url`, `frame_sequence`, and MP4/MOV `video_url` inputs (`2.0 fps`, up to `600` frames) decoded out-of-process via macOS `AVFoundation` (`genie __decode-video`, zero `ffmpeg`).
- **Recipient-channel reasoning & `<atem:...>` tools**: Streaming state machine separates multi-segment `to=self` (reasoning), `to=commentary`, `to=<tool_name>` (`<atem:function_calls>` / `<atem:invoke>` / `<atem:parameter>`), and `to=user` blocks across OpenAI Chat/Responses and Anthropic Messages (`output_config.effort` mapped to `reasoning_effort`).
- **DFlash2 speculation**: Auto-discovers bundled `<model>/speculator/` (`meta-models/Muse-Glimmer-1.5-30B-assistant`, `5`-layer `BF16`, `block_size = 16`). Checkpoints are published as `gpustack/Muse-Glimmer-1.5-30B-MLX-{4,5,8}bit-dynamic`.
- **Teacher-forced perplexity (`genie eval-ppl`)**: Run `genie eval-ppl --model-hf gpustack/Muse-Glimmer-1.5-30B-MLX-4bit-dynamic --corpus <path> [--max-tokens <n>] [--kv-format <bf16|int8|hqk4v3|fp32>] [--activation-format <auto|bf16|int8|fp32>]` to emit one JSON line (`{"perplexity": ..., "token_count": ..., "mean_nll": ...}`). Also supports `qwen4_moe` / `qwen4_moe_text` (for example, `gpustack/Swift-Qwen4-35B-A3B-MLX-4bit-dynamic`) and `mistral_large5` checkpoints.

#### `NemoChonk-Nano-95B-A7B-Preview` (`mistral_large5`) Notes

```sh
# Serve MLX dynamic checkpoint (Context-First Default-Lazy MXFP4 streaming + bundled speculator or native MoE-MTP)
genie serve --model-hf gpustack/NemoChonk-Nano-95B-A7B-Preview-MLX-4bit-dynamic

# Serve with explicit DFlash2 drafter or native 3-token MoE-MTP tuning
genie serve --model-hf gpustack/NemoChonk-Nano-95B-A7B-Preview-MLX-4bit-dynamic \
  --speculative-hf TensorFold/NemoChonk-Nano-95B-A7B-DFlash2
genie serve --model-hf gpustack/NemoChonk-Nano-95B-A7B-Preview-MLX-5bit-dynamic \
  --speculative-max-proposals 3
```

- **Hybrid trunk & Context-First Default-Lazy `MXFP4` streaming**: `40`-layer trunk (`32` Rank-3 Gated DeltaProduct + `8` NoPE Sparse-MQA + token-level DSA `topk = 2048`, `28` LatentMoE layers with `512` routed OCP `MXFP4` experts `top-10` + `1` shared expert, `4` dense FFN layers, `3`-stream wide residual, `1M` native context). Opens with `0` cold routed-expert reads (`MoeLayerSlotPool::allocate_single`) and promotes to `FullResident` in place when UMA headroom holds.
- **Lazy 30-layer Pixtral vision**: Vision weights load on demand (`ensure_vision_encoder`) on the first multimodal request, keeping text-only UMA footprint at `0 B` vision overhead (`image_url` in `serve` and `--image` in `generate`; `--frames` and `video_url` are unsupported).
- **Dual speculation (`DFlash2` & native 3-token MoE-MTP)**: Uses explicit (`--speculative` / `--speculative-hf`) or auto-discovered `<model>/speculator/` `DFlash2` when it fits UMA, automatically falls back to built-in native 3-token MoE-MTP (`mtp.layers.0`, tunable via `--speculative-max-proposals 1..3`) when MTP weights are present, or runs `LookupOnly` when `--speculative-lookup-window > 0` (disable all with `--no-speculative`; on Apple8 `HalfMma` GPUs default verify width stays `<= 8` rows).
- **Reasoning & JSON-native tool calls**: Parses `[THINK]...[/THINK]` reasoning (`reasoning_effort`: `low` omits `[THINK]`; `medium`/`high`/`xhigh`/`max` enable `[THINK]`) and `[TOOL_CALLS]<name>[ARGS]<json_object>` streaming tool calls across OpenAI Chat/Responses and Anthropic Messages.

Non-streaming responses return a `chat.completion` object with `choices[0].message` (`role`, `content`, `tool_calls`, optional `reasoning_content`), `finish_reason` (`"stop"`, `"length"`, or `"tool_calls"`), `usage` (`prompt_tokens`, `completion_tokens`, `total_tokens`, and `prompt_tokens_details.cached_tokens`), and `genie.timings` (`ttft_ms` or `null` if no token was produced, and `total_ms`).

Streaming responses (`"stream": true`) emit Server-Sent Events (`chat.completion.chunk`) with an assistant role delta, `content` / `reasoning_content` / `tool_calls` deltas, a final chunk containing `finish_reason`, `usage` (including `prompt_tokens_details.cached_tokens`, omitted when `stream_options.include_usage` is `false`), and `genie.timings`, and `data: [DONE]`.

### `POST /v1/messages` & `POST /v1/messages/count_tokens` (Anthropic Messages API)

Native Anthropic Messages protocol support for coding agents such as Claude Code (`ANTHROPIC_BASE_URL=http://127.0.0.1:8000` and `ANTHROPIC_API_KEY=local`):

- Accepts `model`, `max_tokens`, `messages` (string or content blocks: `text`, `image`, `thinking`, `tool_use`, `tool_result`), `system` (string or block array with optional `cache_control`), `tools`, `tool_choice` (`auto`/`any`/`tool`/`none`), `thinking` (`{"type": "enabled", "budget_tokens"?: N}` with positive integer `N`, `{"type": "disabled"}`, or `{"type": "adaptive"}`), `output_config` (`{"effort"?: "none"|"minimal"|"low"|"medium"|"high"|"xhigh"|"max"}`), `context_management` (`{"edits": [{"type": "clear_thinking_20251015", "keep"?: "all" | {"type": "thinking_turns", "value": N}}]}` defaulting `keep` to the last `1` assistant turn), `temperature`, `top_p`, `top_k`, `stop_sequences`, and `stream`.
- Non-streaming returns an Anthropic `message` JSON object (`content` blocks for `thinking`, `text`, `tool_use`; `stop_reason` `end_turn` / `max_tokens` / `tool_use`; `usage` partitioned into `input_tokens`, `cache_creation_input_tokens`, and `cache_read_input_tokens` whose sum equals total prompt tokens, plus `output_tokens`).
- Streaming (`"stream": true`) emits Anthropic SSE events (`message_start`, `content_block_start`, `content_block_delta`, `content_block_stop`, `message_delta`, `message_stop`); `message_delta.usage` carries the final partitioned `input_tokens`, `cache_creation_input_tokens`, `cache_read_input_tokens`, and `output_tokens`.
- Errors on `/v1/messages*` use Anthropic's `{"type": "error", "error": {"type": ..., "message": ...}}` envelope.
- `POST /v1/messages/count_tokens` returns `{"input_tokens": <n>}` using the same request schema.

### `POST /v1/responses` (Stateless OpenAI Responses API)

Stateless OpenAI Responses endpoint compatible with Codex CLI and OpenAI Responses SDKs:

- Accepts `model`, `instructions`, `input` (string or structured items: `message`, `function_call`, `function_call_output`, `reasoning` including `encrypted_content`), `include` (e.g. `["reasoning.encrypted_content"]`), flat `tools`, `tool_choice`, `max_output_tokens`, `temperature`, `top_p`, `reasoning` (`effort`, `budget_tokens`), `thinking_budget`, `preserve_thinking`, and `stream`.
- Rejects stateful `previous_response_id` explicitly with `400 unsupported_parameter`.
- Supports both JSON `response` objects and SSE streaming events (`response.created`, `response.output_item.*`, `response.output_text.delta`, `response.reasoning_text.*`, `response.function_call_arguments.*`, `response.completed`), emitting `encrypted_content` on `type: "reasoning"` items so stateless clients preserve multi-turn chain-of-thought across tool calls, with `usage` carrying `input_tokens`, `input_tokens_details.cached_tokens`, `output_tokens`, and `total_tokens`.

### `POST /v1/systemone` (SystemOne / Jev / Clef Decision API)

Single-pass calibrated decision endpoint for non-autoregressive `ModelKind::Decision` checkpoints (such as `Cloudflare/clef-flash` on `qwen3_5`, `Cloudflare/clef-2` on `qwen4_moe` / `Qwen4MoeForConditionalGeneration` + `JointSchemaHead`, and Genie-converted MLX dynamic variants), reusing `POST /v1/systemone` and `GET /v1/models` with zero new HTTP endpoints and full sleep/wake lifecycle integration:

- **Tolerant forward-compatible parsing**: Accepts `model` (optional when a single decision model is attached), `state` (arbitrary JSON value), `questions` (keyed JSON object), optional `max_length` (positive integer, clamped to the served `--context`; `0`, negative, or non-integer values return `400`), optional `max_state_tokens` (non-negative integer; `0` allowed, negative or non-integer values return `400`), and optional JSON inline/URL images (`assets` map with `data_base64` / `mime_type` referenced by placeholder key in `state`, or Clef positional `images` array bounded by `--max-images` / `GENIE_MAX_IMAGES`). Unrecognized metadata/extension fields are ignored so future protocol additions do not break clients.
- **Supported primitives**:
  - `noul` (optional `instructions`, optional `criteria` object with `true`/`false` descriptions, returning `{"type": "noul", "noul": <f64>}`)
  - `choice` (optional `instructions`, required `criteria` `{id: description}` object with 1–255 options, returning `{"type": "choice", "choice": "<id>", "confidence": <f64>, "probabilities": {<id>: <f64>, ...}}`)
  - `score` (optional `instructions`, required `criteria` array of 2–10 rubric levels, returning `{"type": "score", "score": <expected_f64>, "confidence": <f64>, "legend": {...}, "probabilities": {"0": <f64>, ...}}`)
- **Explicit rejections & error envelopes**: Uses Jev-compatible `{"detail": ...}` error payloads (`400` for unsupported `box` questions or `videos`, `400` for exceeding `--max-images`, `400` for invalid `max_length`/`max_state_tokens`, `400` for model kind mismatch without waking sleeping models, `413` over `32 MiB`, `415` for `multipart/form-data`, `404` for unknown model).
- **Coherent prefix caching & LPM bursts**: Prefix chunks strictly below `schema_offset` reuse cached pages across questions sharing the same `state` or document prefix — 3-track `(KV, GDN, BF16 memory)` on `qwen3_5` (`clef-flash`) and coherent 4-track `(QSA KV+Indexer, GDN, PLE, BF16 memory)` prefix caching on `qwen4_moe` (`clef-2`) — and concurrent bursts order by Longest Prefix Match.

Example request:

```sh
curl -s http://127.0.0.1:8000/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "clef-flash",
    "state": {"invoice_total": 12450, "po_total": 12000, "vendor_verified": true},
    "questions": {
      "needs_review": {"type": "noul", "instructions": "Does this invoice require manual review?"},
      "severity": {
        "type": "choice",
        "instructions": "Classify the discrepancy severity.",
        "criteria": {"none": "Matches PO", "minor": "Under 5%", "major": "Over 5%"}
      }
    }
  }'
```

### `POST /v1/audio/transcriptions` (OpenAI Audio Transcription API)

Offline speech-to-text endpoint for `ModelKind::Transcription` (`"transcription"`) checkpoints such as `CohereLabs/cohere-transcribe-2.0` and `CohereLabs/cohere-transcribe-2.0-nano` (`cohere_asr_v2`, 14 supported languages: `ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh`). Multipart parsing is streaming and field-order-independent (uploading `file` before `model` is supported), bounded by `--max-audio-bytes` / `GENIE_MAX_AUDIO_BYTES` (default `100 MiB`) before model wake.

- **Pure-Rust audio decoding (zero `ffmpeg`)**: Decodes `WAV` (PCM16/24/F32), `FLAC`, `MP3`, `M4A/AAC-LC`, and `OGG` (Vorbis & Opus) in-binary with `#![forbid(unsafe_code)]`, downmixing stereo to mono before group-delay-compensated 16 kHz resampling. Streaming PCM limits enforce a maximum duration (`7,200 s` / `2 h`, returning HTTP `413` on decompression bombs) and a minimum length of `320` samples (`2` Mel frames, returning HTTP `400`).
- **Multipart form fields (`multipart/form-data`, non-multipart returns `415`)**:
  - `file` (required): non-empty audio file bytes.
  - `model` (required): served model ID (`kind == "transcription"`; mismatched model kinds return `400` before waking sleeping models).
  - `language` (optional): case-insensitive ISO-639-1 code (`ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh`), or omitted / `""` / `"auto"` for automatic language detection (`"unknown"` in `verbose_json`).
  - `response_format` (optional, default `json`): `json` (`application/json`, `{"text": "..."}`), `text` (`text/plain; charset=utf-8`), `verbose_json` (`application/json`, returning `task`, `language`, `duration`, `text`, `words`, `segments`), `srt` (`text/plain; charset=utf-8`, 1-based cues with `,` ms separator), or `vtt` (`text/vtt; charset=utf-8`, `WEBVTT\n\n` header with `.` ms separator).
  - `timestamp_granularities[]` or `timestamp_granularities` (optional): `word` and/or `segment`; requires `response_format = verbose_json` (otherwise returns HTTP `400`). Defaults to `["segment"]` for `verbose_json`.
  - `temperature` (optional, default `0.0`): finite number in `[0.0, 1.0]` (out-of-range or `NaN` returns HTTP `400`).
  - `prompt` (optional): empty/whitespace `""` is accepted as a no-op; non-empty `prompt` returns HTTP `400 unsupported_parameter`.
  - `stream` (optional): `false` is accepted; `stream = true` returns HTTP `400 unsupported_parameter`.
  - `transcript_mode` (optional extension, default `verbatim`): `verbatim` (preserves spoken fillers/disfluencies) or `clean`.
  - `timestamp_resolution` (optional extension, default `10ms`): `10ms` (dilated Conv1d + GroupNorm boundary head) or `80ms` (CTC encoder frames).
- **Default acoustic dither**: `genie serve` and `genie transcribe` default feature-extraction dither to the model's `processor_config.json` value (`1e-5`, deterministic seeded Gaussian dither), suppressing digital-silence hallucinations (`0.0%` across all shipped checkpoints).
- **Known upstream limitations**: Offline disjoint chunking only (splits audio `> 35 s` at minimum-energy quiet points inside `[30 s, 35 s]`, zero live streaming); no speaker diarization; no free-form custom prompting or vocabulary boosting; automatic language detection degrades on clips under `3–4 s` and does not emit a detected language label.

Example request:

```sh
curl -s http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=cohere-asr \
  -F file=@sample.wav \
  -F response_format=verbose_json \
  -F 'timestamp_granularities[]=word' \
  -F timestamp_resolution=10ms
```

### `POST /v1/audio/alignments` (Forced Word Alignment API)

Standalone encoder-only forced alignment for `ModelKind::Transcription` checkpoints. Runs only the FastConformer encoder (early-exiting after layer `8` for `80ms` or layer `18`/`24` for `10ms`) plus alignment heads and skips the autoregressive decoder completely.

- **Multipart form fields (`multipart/form-data`)**: `file` (required), `model` (required), `text` (required transcript to align, capped at `1 MiB`), `language` (optional ISO-639-1 code or `auto`), and `timestamp_resolution` (`10ms` default or `80ms`).
- **Response JSON (`application/json`)**: `{"words": [{"word": "...", "start": 0.12, "end": 0.45}], "unaligned_words": [...], "alignment_error": null, "duration": 4.2}`. If dense `10ms` boundary alignment falls back to `80ms` CTC timing, `alignment_error` carries the reason.

### Error Codes

OpenAI endpoints (`/v1/models`, `/v1/chat/completions`, `/v1/responses`) return JSON `{"error": {"message": ..., "type": ..., "param": ..., "code": ...}}` (Anthropic endpoints `/v1/messages*` wrap the same conditions in `{"type": "error", "error": {"type": ..., "message": ...}}`):

| HTTP Status | `code` | Meaning |
| --- | --- | --- |
| `400` | `invalid_json` | Malformed JSON body |
| `400` | `missing_required_parameter` | Required field omitted |
| `400` | `invalid_value` | Field type or range invalid |
| `400` | `unsupported_parameter` | Known OpenAI/Responses field not supported |
| `400` | `unknown_parameter` | Unrecognized request field |
| `404` | `model_not_found` | Requested `model` does not match served ID |
| `404` | `invalid_url` | Unknown HTTP path |
| `405` | `method_not_allowed` | Wrong HTTP method for a served endpoint |
| `413` | `request_too_large` | Body exceeds `1 MiB` |
| `500` | `internal_error` | Engine or stream failure |
| `500` | `malformed_tool_call` | Model emitted unparseable tool call |
| `500` | `tool_choice_unsatisfied` | No tool call emitted when `tool_choice` is required or named |
| `503` | `overloaded` | Engine queue is full |
| `503` | `shutting_down` | Server is shutting down |

- **Pre-prefill admission errors**: Engine admission rejections (`PromptTooLong`, `InvalidRequest`, `Unsupported`) return HTTP `400` JSON before opening an SSE stream on both `"stream": false` and `"stream": true` across `/v1/chat/completions`, `/v1/responses`, and `/v1/messages`. Mid-generation device or tool-call framing errors occurring after HTTP `200` SSE headers flush emit an in-stream SSE error event.
- **Tool-call passthrough and duplicate parameters**: Syntactically valid tool calls targeting unoffered tool names are passed through to the client rather than failing with `500`, and duplicate parameter keys keep the last value.
- **Mid-conversation `system`/`developer` messages**: Any `system` or `developer` message appearing after the leading system prefix is normalized to a `user` turn in chronological order to preserve prefix caching and strict chat templates.

Reserved error shapes defined in [crates/server/src/error.rs](../crates/server/src/error.rs) (`headers_too_large`, `content_length_required`, `chunked_not_supported`, `malformed_request`, `http_version_not_supported`) are not emitted by the HTTP layer.

### Coding Agent Configuration

#### Claude Code

Create or edit `~/.claude/settings.json` (note that `ANTHROPIC_BASE_URL` omits `/v1`):

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "http://127.0.0.1:8000",
    "ANTHROPIC_AUTH_TOKEN": "local",
    "ANTHROPIC_MODEL": "genie"
  }
}
```

#### Codex

Create or edit `~/.codex/config.toml` (note that OpenAI-compatible `base_url` requires the `/v1` suffix):

```toml
model = "genie"
model_provider = "genie"

[model_providers.genie]
name = "Genie"
base_url = "http://127.0.0.1:8000/v1"
wire_api = "responses"
requires_openai_auth = true
```

### HTTP Examples

List the served model and its sampling limits:

```sh
curl -s http://127.0.0.1:8000/v1/models | python3 -m json.tool
```

Send a non-streaming chat completion request:

```sh
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "genie",
    "messages": [{"role": "user", "content": "Explain prefix caching in one sentence."}],
    "max_tokens": 64,
    "temperature": 0.0
  }'
```

Send a streaming chat completion request:

```sh
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "genie",
    "messages": [{"role": "user", "content": "Count from 1 to 5."}],
    "stream": true
  }'
```

## `genie generate`

Run greedy single-prompt text continuation on stdout (progress logs go to stderr):

```sh
genie generate --model <dir-or-gguf> [--ple <engram-or-ple.gguf>] [--mmproj <mmproj.gguf> | --no-vision] --prompt <text> [--max-tokens <n>] [--context <n|auto>]
genie generate --model-hf <owner/repo[:variant][/subdir][@rev]> --prompt <text> [--max-tokens <n>] [--context <n|auto>]
```

| Flag | Default | Description |
| --- | --- | --- |
| `--model <dir-or-gguf>` | required (or `--model-hf`) | Local model directory or `.gguf` backbone shard file (auto-discovers split shards & PLE; mutually exclusive with `--model-hf`) |
| `--gguf-shard <path>` / `--ple <path>` | auto-discovered if unambiguous | Repeatable auxiliary GGUF shard (`--ple` is an alias for `--gguf-shard`; env: `GENIE_GGUF_SHARDS`, `GENIE_PLE`) |
| `--mmproj <path>` | header-verified auto-discovery (`BF16 > Q8_0`) | Explicit multimodal vision projector GGUF file (`deepseek41v` `BF16`/`Q8_0` or `qwen3vl_merger` `BF16`; env: `GENIE_MMPROJ`; mutually exclusive with `--no-vision`) |
| `--no-vision` | off | Disable multimodal vision projector loading and auto-discovery (`env: GENIE_NO_VISION=1`; mutually exclusive with `--mmproj`) |
| `--model-hf <owner/repo[:variant][/subdir][@rev]>` | required (or `--model`) | Download/reuse a SafeTensors or GGUF model (with optional `:variant` or `/subdir`) from Hugging Face Hub in the standard HF cache (env: `GENIE_MODEL_HF`) |
| `--reasoning-effort <lvl>` | model default (`75` on `deepseek41`) | Thinking/reasoning effort (`1..=100`, `0`/`off`/`none`/`no_think`, or `low`/`medium`/`high`/`xhigh`/`max`; env: `GENIE_REASONING_EFFORT`) |
| `--speculative <dir-or-gguf>` / `--draft-model <dir-or-gguf>` | `<model>/speculator/`, `<model>/dfly/`, or sibling `dspark-*.gguf` if present | Explicit local drafter checkpoint directory or DSpark `.gguf` file (mutually exclusive with `--speculative-hf`) |
| `--speculative-hf <owner/repo[/subdir][@rev]>` | unset | Download/reuse a safetensors drafter from Hugging Face Hub in the standard HF cache (env: `GENIE_SPECULATIVE_HF`) |
| `--no-speculative` | off | Disable `<model>/speculator/`, `<model>/dfly/`, and `dspark-*.gguf` auto-discovery |
| `--speculative-lookup-window <n\|k>` | `131072` (`128k`) | Trailing-window suffix automaton (SAM) lookup capacity in tokens (`0` disables lookup; accepts `k`/`m` suffixes; env: `GENIE_SPECULATIVE_LOOKUP_WINDOW`) |
| `--no-speculative-lookup` | off | Disable suffix automaton prompt-lookup completely (`GENIE_NO_SPECULATIVE_LOOKUP=1`) |
| `--prompt <text>` | required | Raw text prompt to continue |
| `--max-tokens <n>` | `32` | Tokens to generate (`>= 1`) |
| `--context <n\|auto>` | `auto` (UMA-aware, 1024-aligned) | Token cache capacity (`>= 1`) or `auto` |
| `--kv-format <fmt>` | `bf16` | Full-attention KV cache precision (`bf16`, `int8`, `hqk4v3`, or `fp32`) |
| `--kv-pool-bytes <n>` | auto-sized | Explicit byte ceiling for the unified Metal physical KV page pool (`>= 1`) |
| `--no-ane-accelerate` | off | Disable the startup-calibrated Neural Engine prefill lane below |
| `--no-expert-streaming` | off | Sole opt-out from Context-First Default-Lazy NVMe MoE expert streaming; eagerly loads all routed experts into UMA (`GENIE_NO_EXPERT_STREAMING=1`; cannot be combined with `GENIE_EXPERT_CACHE_BYTES`) |
| `--no-async-schedule` | off | Disable asynchronous CPU/GPU/ANE pipeline overlap (ANE co-prefill, 1-step GPU lookahead, background `EngramPrefetcher`, and mid-forward non-blocking command-buffer splits) and run strict synchronous step-by-step execution (`GENIE_NO_ASYNC_SCHEDULE=1`) |
| `--image <path>` | none | PNG, JPEG, or WebP file (repeatable, max 16 images) |
| `--frames <directory>` | none | Directory of same-sized image frames sorted by filename byte order at 2 fps (repeatable) |

Example:

```sh
genie generate --model /path/to/converted-model --prompt "The quick brown fox" --max-tokens 32
```

Passing `--image` on `hy_v4_flash`, `deepseek41` (`DeepSeek-V4.1-Flash` with `deepseek41v` `mmproj` GGUF), or `qwen4exp` (`Qwen3.8-Flash-Next` with `qwen3vl_merger` `mmproj` GGUF) runs native static-image multimodal inference (with `--frames` refused). On other architectures or when `--frames` is passed, `genie generate` plans the visual inputs from file headers (`<= 16` images, `<= 64` sampled frames, `<= 8192` merged tokens), prints the plan to stderr, and exits refusing inference because their visual inference runs through `genie serve`. Passing a non-autoregressive `decision` checkpoint (containing `joint_head_config.json` + `joint_head.safetensors`) to `genie generate` is refused immediately with guidance to serve it via `genie serve` and `POST /v1/systemone`. Passing a `cohere_asr_v2` transcription checkpoint to `genie generate` is refused immediately with guidance to use `genie transcribe` or `genie serve`.

## `genie transcribe`

Run offline speech transcription or standalone encoder-only forced alignment on a `cohere_asr_v2` checkpoint:

```sh
genie transcribe (--model <directory> | --model-hf <owner/repo[/subdir][@rev]>) \
                 <audio-path> [--language <iso|auto>] \
                 [--transcript-mode <verbatim|clean>] \
                 [--response-format <json|text|verbose_json|srt|vtt>] \
                 [--timestamps <none|word|segment>] \
                 [--timestamp-resolution <10ms|80ms>] \
                 [--align <text>]
```

| Flag | Default | Description |
| --- | --- | --- |
| `<audio-path>` | required | Audio file (`WAV`, `FLAC`, `MP3`, `M4A/AAC-LC`, `OGG` Vorbis & Opus) |
| `--model <directory>` | required (or `--model-hf`) | Local ASR checkpoint directory |
| `--model-hf <repo>` | required (or `--model`) | Hugging Face Hub repo (`owner/repo[/subdir][@rev]`); mutually exclusive with `--model` |
| `--language <iso\|auto>` | `auto` | Optional ISO-639-1 language code (`ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh`) or `auto` |
| `--transcript-mode <mode>` | `verbatim` | Transcript style: `verbatim` or `clean` |
| `--response-format <fmt>` | `text` (or `verbose_json` with `--timestamps`) | Output format: `json`, `text`, `verbose_json`, `srt`, or `vtt` |
| `--timestamps <mode>` | `none` | Timestamp granularity: `none`, `word`, or `segment` |
| `--timestamp-resolution <res>` | `10ms` | Alignment head resolution: `10ms` or `80ms` |
| `--align <text>` | none | Run standalone encoder-only forced alignment for `<text>` and emit JSON (skips the decoder) |


## Startup Entry Log

Both `genie serve` and `genie generate` emit one structured single-line `genie: startup` entry to stderr once the model and runtime policy are resolved:

```text
genie: startup | device=Apple M5 Max (apple10, metal4, tier=tensor_ops) | model=qwen3_5 (dense, context=16384, concurrency=8) | precision=weights=q4g64, kv=bf16, activation=bf16 | prefill=ane (share=7/34 (21%), min_rows=512, gain=+14.2%, cached) | speculative=dflash2 (drafter=dflash2-bf16, spec_max_lanes=8) | prefix_cache=on (page_size=32, hot_budget=10.5 GiB, cold_tier=off)
```

Every runtime alignment decision is printed explicitly — never silently skipped. When prefill stays on pure GPU, `prefill=` reports the exact reason (`disabled (--no-ane-accelerate)`, `non-dense FFN`, `unsupported family (...)`, `net gain ... < 5.0% threshold`, `tight UMA headroom (...)`, or compile/verify failure). Sparse-MoE models also include `experts=resident` or `experts=streamed (<resident>/<total> GiB, <pct>% slots)`.

## Neural Engine Prefill

Prefill acceleration is opt-out only and frozen once at startup from the model architecture, device Metal GPU family, cached Roofline calibration, UMA memory headroom, and `--no-ane-accelerate` (both `generate` and `serve`):

- **Apple9+ (M3 / M4 / M5 and newer) on dense `Q4G64` FFN models:** runs cached hardware Roofline calibration (`DEFAULT_MIN_GAIN = 0.05` net speedup over pure GPU + UMA headroom check + per-bucket `min_rows` cutoff). Enables the Neural Engine FFN co-prefill lane only when net gain meets `>= 5%` and memory headroom holds; otherwise falls back to pure GPU with an explicit reason cached on disk for `< 1 ms` repeat startups. Pass `--no-ane-accelerate` to force pure GPU without probing.
- **Sparse-MoE / non-dense models (e.g. `inkling2_loop`, `hy_v4_flash`, `clover_moe`, `mistral_large5`):** pure GPU (`non-dense FFN`).
- **Apple7 / Apple8 (M1 / M2):** pure GPU (ANE hard-disabled to avoid IOGPU interactivity watchdog stalls).

A build without the `ane-prefill` feature compiles none of the private binding.

### What it does

A prefill block meeting the calibrated `min_rows` cutoff (`512–2048` rows) splits every layer's gate/up/down three ways:

- the GPU keeps the leading channels of gate and up and the leading inputs of down, through its ordinary kernels;
- the ANE takes the remaining channels as one W8A8 program: the GPU requantizes the model's own affine 4-bit group-64 weight rows to int8 under a Hadamard rotation (blocks of 128 for the hidden inputs, 512 for the intermediate), stages them one layer ahead into double-buffered IOSurfaces, and rotates and quantizes the normed activations per token;
- the ANE's partial down projection joins the GPU's own in fp32, with both of its scales multiplied there.

The program is plain-text MIL, compiled once at startup and cached under the system's per-user cache directory, keyed by a digest of its source and constants. One function per row bucket covers 512-2048 rows in steps of 128; short prompts below the calibrated `min_rows` cutoff stay on the GPU alone.

### Flags and budget

| Knob | Default | Meaning |
| --- | --- | --- |
| `--no-ane-accelerate` | off | Force pure GPU prefill (disables startup ANE calibration and co-prefill on Apple9+) |
| `GENIE_ANE_SHARE=<n>` | auto-calibrated via cached Roofline probe | Override the units of intermediate channels the ANE takes (blocks of 512); the GPU keeps the rest |
| device-memory budget | 1 GiB (plus 512 MiB UMA headroom reserve) | The lane refuses to build past this; the surfaces, the rotated rows and the row scales are counted |

The lane allocates roughly 133 MiB on the 27B shape at its default share (8 of 34 units).

### Synchronization and fallback semantics

Each served layer pipelines GPU and ANE over one `MTLSharedEvent` without blocking the host thread between layers:

1. GPU rotates and packs the layer's normed activations, encodes `encodeSignalEvent:value:` on the current command buffer, and commits it immediately (non-blocking) while enqueuing the ANE evaluation.
2. A fresh command buffer on the same queue immediately runs the GPU's leading-channel `gate`, `up`, SwiGLU, `down` (using the tensor-operations path when supported), and next-layer int8 weight staging in parallel with the ANE.
3. The GPU hardware-waits on the shared event (`encodeWaitForEvent:value:`) right before `ane_ffn_join` accumulates the ANE partial output in fp32.

The lane is a three-state machine, and every transition is observable on stderr:

- **Unavailable** — the lane was asked for but could not be built: the private framework is missing, a selector's type encoding changed, the service would not compile or load the program inside its bound, the shape cannot be split, the memory budget does not hold, or the startup self-check missed its bound (a relative RMS error above 10% against the GPU's own FFN over the same channels, or any non-finite value). The model is untouched and serving is GPU-only from the first token.
- **Ready** — the lane serves prefill blocks of 512-2048 rows.
- **Retired** — the first failure of a serving lane (an evaluation that cannot start, one the service reports failed, one that does not report within two seconds of its command, or a non-finite value the join flags) raises the shared event so pending GPU waits unblock, stops the split for the life of the process, and re-runs the failed text block on the GPU alone from its gated-delta state snapshot.

Decode (one row at a time) never touches the lane.

### Measuring

Compare default startup routing against pure GPU on an Apple9 device with `GENIE_TRACE_PROBE=1`:

```sh
GENIE_TRACE_PROBE=1 genie serve --model <directory> --context 4096 --no-ane-accelerate &
# post a long prompt (>= 512 tokens) and read the ttft figure on stderr
```

The single-layer FFN split runs faster than GPU alone on high-core Apple Silicon (`~18.5%` faster FFN at 512 rows on Apple10), while end-to-end 512-row prefill speedup depends on the share of prefill time spent in FFN versus attention/GDN on a given chip. Sweep `GENIE_ANE_SHARE` for the target device.
