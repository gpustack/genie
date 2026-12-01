# Benchmarking

[tools/bench/](../tools/bench/) is a single-command cross-engine benchmark suite for Apple Silicon that cross-validates **`genie`** against other local inference engines over their OpenAI-compatible HTTP APIs.

## Quick Start

Run the default comparison (prepare cached target models and DFlash2 drafters, pull/build latest engines, run baseline and `+dflash2` suites sequentially under an exclusive host lock, and print the Markdown tables):

```sh
make bench
```

Compare DFlash2 speedup across multiple catalog models in one command:

```sh
python3 tools/bench/run.py \
  --models qwen3.8-27b,qwen3.5-9b \
  --engines genie,llama.cpp,mlx-lm,uzu,splash \
  --speculative-mode both \
  --force-drafter \
  --suites prefill,decode,cached,concurrent
```

## Engine Factory Defaults & Alignment Matrix

Every benchmarked engine ships with different out-of-the-box precision, caching, batching, and acceleration defaults. The table below records the factory defaults verified from each engine's CLI and source code:

| Engine | Default Weights | Default KV Cache (`K/V`) & State | Default Activations | Vision (ViT) | Default Concurrency / CB | Default Prefix Cache | Speculative / DFlash2 Default | Neural Engine (ANE) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`genie`** | MLX `Q4G64`, Genie dynamic, or native `uzu` | `bf16` KV (`--kv-format`); `fp32` live GDN; cached GDN state follows `--kv-format` (`exact` for `bf16`/`fp32`, `int8` for `int8`; override with `--cached-state-format`) | `bf16` (optional `int8` / `auto`) | Native (`BF16` weights) | `8` (`--concurrency 8`, continuous batching) | **On** (RAM 32-tok radix pages + scoped SSD cold tier `4g` default; `--no-prefix-cache-cold` disables SSD) | Auto-loads `<model>/speculator/` (`BF16` / `FP8`); `--no-speculative` disables | Apple9+ auto-calibrated on dense Q4G64 FFN (enabled when Roofline net gain `>= 5%` and UMA headroom holds; `--no-ane-accelerate` disables); Apple7/8 and sparse-MoE pure GPU |
| **`uzu`** | Mirai 4-bit asym G64 + Block-32 RHT | `bf16` KV; `f32` GDN / conv state | `bf16` (RHT linear; `i8` for Trellis) | Unsupported | `1` (single `Mutex<ChatSession>`, serialized) | **On** (`--prefix-cache`, single-session prefix reuse) | Bundled `<model>/speculator/` (`4`-bit quantized DFlash2, `block = 16`, always on when bundled) | Unused (pure GPU) |
| **`splash`** | GGUF or MLX 4/5-bit safetensors | **`int8`** KV (`--kv-format int8`); running state `fp32`, cached state **`int8`** | **`auto`** (M5+ uses **INT8 / W4A8** on MLX 4/5-bit long prefill, `Q8_0`, and `int8` KV attention) | Native MLX or `mmproj` (`BF16`) | `4` (`--max-concurrent-requests 4`, range `1..=8`, continuous batching) | **On** (RAM + SSD `--max-cache-disk auto`, up to 32 GiB) | Always-on DFlash2 (`BF16` drafter) + `--verify-rows auto` dynamic budget | **On** for dense long prefill (`--disable-ane` for GPU-only) |
| **`mlx-dspark`** | MLX `Q4G64` safetensors | `bf16` KV (`--kv-bits 0`; enabling 4/8-bit disables batching) | `bf16` | Unsupported | `1` (`--max-batch 1`; serialized unless raised) | **On** (2 LRU slots + 8192-tok recurrent rungs; SSD off) | `--mode auto` auto-enables DFlash2/DSpark and quantizes drafter to **`4`-bit** (`--drafter-bits 4`) | Unused (optional `--cpu-split`) |
| **`mlx-lm`** | MLX `Q4G64` safetensors | `bf16` KV (`--kv-bits None`; enabling KV quant disables batching) | `bf16` | Processor-gated (not enabled for `Qwen3.8-27B` MLX) | `32` decode / `8` prompt (continuous batching) | **On** (`--prompt-cache-size 10` LRU) | Unsupported on hybrid models (`ArraysCache` non-trimmable) | Unused (pure GPU) |
| **`llama.cpp`** | GGUF (`UD-Q4_K_M`, etc.) | `f16` KV (`-ctk f16 -ctv f16`); `f32` GDN | GGML Metal (`f16`/`bf16`) | `--mmproj` (`BF16`, GPU offload on) | `-1` (`auto`), continuous batching **on** | **On** (`--cache-prompt`, `-cram 8192` MiB, `-sps 0.10`) | Off by default (`-md <gguf> --spec-type draft-dflash2`, `--spec-draft-n-max` default `3`) | Unused (pure GPU) |
| **`strata`** | Proprietary `.strt` (`SQv2-20` default; `M5 EXACT` / `M5 FAST` presets) | `fp16` KV default (`fp8` KV under `M5 FAST`) | `bf16` default (`int8` + `Q8/SF4` lossy under `M5 FAST`) | Native (`.strt` ViT) | Continuous batching **on** | No cross-request radix prefix cache | Off by default; bundled DFlash2 under `M5 FAST` (`15.0%` greedy match — lossy) | Unused (pure GPU) |

### Comparison Labeling Convention

All result tables and benchmark charts follow a strict naming convention so configuration differences are explicit:

- **Bare engine name** (e.g., `genie`, `uzu`, `splash`, `mlx-dspark`, `mlx-lm`, `llama.cpp`, and their `+dflash2` variants): runs with that engine's own factory defaults (with suite-level context window, concurrency, and prefix-cache on/off controls documented per table).
- **`genie (<engine> config)` / `genie+dflash2 (<engine> config)`**: `genie` adjusted to match `<engine>`'s factory configuration and checkpoint — for example:
  - `genie (uzu config)`: `genie` natively loads `uzu` Block-32 Hadamard checkpoints (such as the exact `trymirai/Qwen3.8-27B-M` directory) with `--genie-kv-format bf16 --genie-activation-format bf16 --genie-no-ane-accelerate` (and matching speculative drafter when comparing `+dflash2`).
  - `genie+dflash2 (splash config)`: `genie` loading the same checkpoint + DFlash2 drafter as `splash` with `--genie-kv-format int8 --genie-activation-format int8` (plus `--genie-cached-state-format int8` on hybrid GDN models such as `Qwen3.8-27B` to match `splash`'s default `int8` cached states) and aligned concurrency / prefix-cache flags.
- **`<engine> (genie config)` / `<engine>+dflash2 (genie config)`**: `<engine>` adjusted to match `genie`'s factory defaults — for example:
  - `splash+dflash2 (genie config)`: `splash` configured with `--splash-aligned --splash-disable-ane` (`--kv-format bf16 --state-format fp32 --cached-states exact --activations bf16 --verify-rows all --disable-ane` on hybrid dense models; `--kv-format bf16 --activations bf16 --verify-rows all` on sparse-MoE `Inkling-2-Mini`) to match `genie`'s exact `bf16` KV / `fp32` live state / `exact` cached state / `bf16` activation defaults on pure GPU. Passing `--splash-disable-ane` alone without `--splash-aligned` keeps `splash`'s default `int8` KV, `auto` W4A8 activations, and `auto` verify rows and is recorded as `factory + GPU-only`, never `(genie config)`.

Every `tools/bench/run.py` run emits an **Arm Alignment & Launch Parameters** table in `summary.md` and structured `alignment` + `server_cmd` fields in `results.json` so each reported row can be traced to its exact server flags.

## Unified Cache Directory (`$BENCH_HOME`)

All target models, DFlash2 drafters, engine checkouts/builds, and benchmark outputs live under `$BENCH_HOME` (default `~/.cache/genie-bench`, overridable with `--home` or `BENCH_HOME`):

```text
$BENCH_HOME/
├── models/
│   └── <model>/
│       ├── mlx/                    # Target MLX 4-bit shared by genie, mlx-lm, and mlx-dspark
│       ├── gguf/                   # Target GGUF (+ mmproj-BF16.gguf) shared by llama.cpp and splash
│       ├── uzu/                    # Mirai model bundle used by uzu
│       ├── strata/                 # Proprietary .strata packs (+ Vision .strata) used by strata
│       ├── genie/                  # Optional pre-converted Genie Q4G64 override
│       ├── dflash2-bf16/           # Shared DFlash2 drafter for genie, mlx-dspark, and splash
│       └── dflash2-gguf/           # llama.cpp GGUF DFlash2 drafter
├── engines/
│   ├── llama.cpp/                  # Cloned/pulled latest source + Metal CMake build
│   ├── mlx-lm/                     # Cloned/pulled latest source + isolated venv
│   ├── mlx-dspark/                 # Cloned/pulled latest source + isolated venv
│   ├── uzu/                        # Cloned/pulled latest source + cargo release build
│   ├── splash/                     # Cloned/pulled latest source + make build
│   └── strata/                     # Cloned/pulled latest source + strata-inkling CMake build + venv
└── results/<timestamp>-<models>/
    ├── summary.md                  # Per-model tables + Cross-Model DFlash2 Summary
    ├── results.json                # Raw samples, dflash2_comparisons, engine SHAs, host info
    └── logs/                       # Per-(model, arm) engine server logs (+ AgentX artifacts)
```

Models and DFlash2 drafters are downloaded once and reused on subsequent runs. To point an engine at an existing local target model, drafter checkpoint, or prebuilt binary, pass `--model-dir`, `--draft-dir`, or `--engine-bin`:

```sh
python3 tools/bench/run.py \
  --model qwen3.8-27b \
  --engines genie,llama.cpp,splash \
  --speculative-mode both \
  --model-dir genie=/path/to/converted-qwen38-27b \
  --draft-dir genie=/path/to/dflash2-bf16 \
  --draft-dir llama.cpp=/path/to/Qwen3.8-27B-DFlash2-Q8_0.gguf \
  --force-drafter \
  --splash-disable-ane \
  --no-update
```

## CLI Options

| Flag | Default | Description |
| --- | --- | --- |
| `--home <dir>` | `$BENCH_HOME` or `~/.cache/genie-bench` | Unified cache root for models, drafters, engines, and results |
| `--model <key>` | `qwen3.8-27b` | Single catalog model (`qwen3.8-27b`, `inkling-2-mini`, `qwen3.5-9b`, `qwen3.5-27b`, `qwen3.6-35b-a3b`) |
| `--models <list>` | none (uses `--model`) | Comma-separated catalog models for multi-model runs (overrides `--model`) |
| `--engines <list>` | `genie,llama.cpp,mlx-lm,mlx-dspark,uzu,splash,strata` | Comma-separated engines to benchmark |
| `--speculative-mode <mode>` | `both` | `off` (baseline where toggleable), `on` (`+dflash2` arms only), or `both` |
| `--suites <list>` | `prefill,decode,cached,concurrent,multiturn` | Comma-separated workload suites (`prefill`, `decode`, `cached`, `concurrent`, `multiturn`, `vision`, `vision_concurrent`, `agentx`) |
| `--agentx` | off | Opt-in InferenceX AgentX long-horizon coding replay (`semianalysis_cc_traces_weka_062126`; defaults `--context` to `131072`) |
| `--agentx-duration <secs>` | `900` | AgentX profiling duration in seconds (`< 900` adds `--unsafe-override` for quick local probes) |
| `--agentx-concurrency <n>` | `2` | AgentX concurrent trajectory lanes |
| `--prefix-cache <mode>` | `auto` | Server prefix-cache mode (`auto`, `on`, or `off`) |
| `--prefill-lengths <list>` | `512,2048` | Prompt token sizes for cold prefill |
| `--decode-tokens <n>` | `128` | Generated tokens per decode request |
| `--cached-prompt-tokens <n>` | `2048` | Prefix length for cached TTFT replay |
| `--vision-size <WxH>` | `1024x1024` | Synthetic image size for multimodal vision suites |
| `--vision-max-tokens <n>` | `64` | Max output tokens per vision request |
| `--concurrency <n>` | `4` | Single concurrency level for concurrent suite (overridden by `--concurrencies`) |
| `--concurrencies <list>` | none (uses `--concurrency`) | Comma-separated concurrency levels (e.g. `2,4,8`) |
| `--align-concurrency` | off | Pass explicit `-np N` (`llama.cpp`) and `--max-batch N` (`mlx-dspark` baseline) to align max concurrency |
| `--reps <n>` | `3` | Measured repetitions per workload (after 1 warmup) |
| `--context <n>` | `8192` | Context length passed to each server |
| `--force-drafter` | off | Set `GENIE_SPEC_FORCE=1` on Genie's `+dflash2` arm to bypass the 2 GiB memory gate |
| `--genie-kv-format <fmt>` | none (engine default `bf16`) | Forward `--kv-format <bf16\|int8\|fp32>` to `genie serve` |
| `--genie-activation-format <fmt>` | none (engine default `bf16`) | Forward `--activation-format <bf16\|int8\|auto\|fp32>` to `genie serve` |
| `--genie-cached-state-format <fmt>` | none (follows `--kv-format`: `exact` for `bf16`/`fp32`, `int8` for `int8`) | Forward `--cached-state-format <exact\|int8>` to `genie serve` (dormant GDN snapshot format) |
| `--genie-no-ane-accelerate` | off | Forward `--no-ane-accelerate` to `genie serve` for explicit pure-GPU comparisons |
| `--genie-prefix-cache-cold` | off | Enable Genie's scoped SSD cold prefix-cache tier inside an isolated per-run directory under `logs/` |
| `--genie-prefix-cache-disk-quota <size>` | `8g` | Cold-tier SSD quota forwarded to `genie serve` when `--genie-prefix-cache-cold` is set |
| `--splash-aligned` | off | Pass aligned precision/verification flags (`--kv-format bf16 --activations bf16 --verify-rows all`, plus `--state-format fp32 --cached-states exact` on hybrid models) to `splash serve` |
| `--splash-disable-ane` | off | Pass `--disable-ane` to `splash serve` for GPU-only prefill comparisons (combine with `--splash-aligned` for `splash+dflash2 (genie config)`) |
| `--strata-preset <preset>` | `default` | Strata preset: `default` (`SQv2-20`), `m5-exact` (`STRATA_INK_M5MAX_EXACT=1`), or `m5-fast` (`STRATA_INK_M5MAX=1`, lossy) |
| `--no-update` | off | Skip `git pull` on existing engine checkouts |
| `--skip-build` | off | Reuse already compiled binaries without rebuilding |
| `--prepare-only` | off | Download models/drafters and build engines without running HTTP suites |
| `--clean-models` | off | Remove cached model entries under `$BENCH_HOME/models/` (scoped by `--model`/`--models` if given; unlinks symlinks without deleting targets) and exit |
| `--dry-run` | off | Print planned build, download, and server commands without executing them |
| `--model-dir <engine>=<path>` | none | Override cached target model path for an engine (repeatable; single-model runs) |
| `--draft-dir <engine>=<path>` | none | Override cached DFlash2 drafter path for an engine (repeatable; single-model runs) |
| `--engine-bin <engine>=<path>` | none | Use an existing executable for an engine (repeatable) |
| `--pin <engine>=<ref>` | none | Pin an engine repository to a specific commit or tag (repeatable) |

## Measured Metrics

- **Cold Prefill** (`prefill`): median prefill throughput (`tok/s`) and TTFT (`ms`) across unique salted prompts so prefix caches do not skew cold prefill.
- **Steady-State Decode & DFlash2 Speedup** (`decode`): median post-TTFT decode throughput (`(tokens - 1) / (eof - ttft)`) at `temperature = 0`, plus automatic `DFlash2 Speedup` (`decode_dflash2 / decode_baseline`, formatted as `N.NN× (+P.P%)`) and TTFT delta (`ms`) for toggleable engines.
- **Cached TTFT** (`cached`): replay TTFT (`ms`) on a repeated prompt prefix with prefix caching enabled.
- **Concurrent Aggregate Decode** (`concurrent`): aggregate output `tok/s` across `N` simultaneous streaming clients.
- **Guardrails**: peak resident memory (`Peak RSS GiB`) and greedy prefix agreement against the same model's `genie` baseline.

## Benchmark Results

Results below were collected over local loopback OpenAI-compatible HTTP endpoints (`ctx = 8192`, `temperature = 0`, 1 warmup + 3 measured repetitions, median reported) across **latest upstream engine builds** aligned on both **Apple M5 Max** and **Apple M2 Ultra**.

### Checkpoint Selection

To keep cross-engine comparisons fair, `tools/bench/` shares identical upstream MLX checkpoints and DFlash2 drafters wherever engines support the same format, and uses each engine's official native format otherwise:

| Model | Shared MLX 4-bit (`genie`, `splash`, `mlx-lm`, `mlx-dspark`) | Shared DFlash2 / DFly2 Drafter | Native Alternative Formats |
| --- | --- | --- | --- |
| **Qwen3.8-27B** | [`mlx-community/Qwen3.8-27B-4bit`](https://huggingface.co/mlx-community/Qwen3.8-27B-4bit) | [`incoai/Qwen3.8-27B-DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) (`BF16`) | `llama.cpp`: [`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) (`UD-Q4_K_M` + `mmproj-BF16.gguf`) + [`z-lab/Qwen3.8-27B-DFlash2-GGUF`](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2-GGUF) (`Q8_0`)<br>`uzu` (and `genie (uzu config)`): [`trymirai/Qwen3.8-27B-M`](https://huggingface.co/trymirai/Qwen3.8-27B-M) |
| **Inkling-2-Mini** | [`mlx-community/Inkling-2-Mini-4bit`](https://huggingface.co/mlx-community/Inkling-2-Mini-4bit) (and dynamic [`gpustack/Inkling-2-Mini-MLX-4bit-dynamic`](https://huggingface.co/gpustack/Inkling-2-Mini-MLX-4bit-dynamic) with bundled `FP8` drafter) | [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) (`BF16`) | `llama.cpp`: [`unsloth/Inkling-2-Mini-GGUF`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) (`UD-Q4_K_M` + `mmproj-BF16.gguf`)<br>`strata`: [`strata-engine/Inkling-2-Mini-Strata`](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) (`Inkling-2-Mini-SQ-20.strata` + `Inkling-2-Mini-Vision.strata`) |
| **Hy4-Flash** | [`inferencerlabs/Hy4-flash-MLX-Q4s`](https://huggingface.co/inferencerlabs/Hy4-flash-MLX-Q4s) (`genie`) | Bundled `dfly/` inside [`inferencerlabs/Hy4-flash-MLX-Q4s`](https://huggingface.co/inferencerlabs/Hy4-flash-MLX-Q4s) |  |

**Choosing between uniform `Q4G64` and dynamic mixed-precision checkpoints**:

- **Uniform `Q4G64` MLX checkpoints** (e.g., [`mlx-community/Qwen3.8-27B-4bit`](https://huggingface.co/mlx-community/Qwen3.8-27B-4bit) paired with [`incoai/Qwen3.8-27B-DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2)) are used in the cross-engine tables below for 1:1 weight parity across MLX-compatible engines and automatically unlock Apple9+ ANE prefill acceleration on dense `qwen3_5` models.
- **Genie dynamic mixed-precision checkpoints** in the [`gpustack/genie`](https://huggingface.co/collections/gpustack/genie) Hugging Face collection (such as [`gpustack/Qwen3.8-27B-Coder390-MLX-4bit-dynamic`](https://huggingface.co/gpustack/Qwen3.8-27B-Coder390-MLX-4bit-dynamic), [`gpustack/Qwen3.8-27B-Coder390-MLX-5bit-dynamic`](https://huggingface.co/gpustack/Qwen3.8-27B-Coder390-MLX-5bit-dynamic), and [`gpustack/Inkling-2-Mini-MLX-4bit-dynamic`](https://huggingface.co/gpustack/Inkling-2-Mini-MLX-4bit-dynamic)) are converted with [`tools/convert/`](../tools/convert/) to preserve higher bit-width on sensitive projections and ship with bundled `speculator/` weights. They run pure GPU on dense models and are intended for coding-agent or production workloads that prioritize higher output precision over ANE prefill.

### Tested Engine Versions & Reproducibility

| Engine | Version / Commit | Weights (`Qwen3.8-27B` 4-bit) | KV / State Precision | DFlash2 Drafter (`block = 8`) | Unsupported / Skipped Workloads (Exact Reasons) |
| --- | --- | --- | --- | --- | --- |
| **`genie`** | `8d934eef` (`07499c29` on M2 Ultra & `Qwen3.8-27B`) | MLX `Q4G64` (`15.0 GiB` VLM) | `BF16` KV / `FP32` GDN (`BF16` default; `INT8` KV & W4A8 optional) | Shared `DFlash2-BF16` (plus optional `FP8 e4m3` on `Inkling-2-Mini` and bundled `uzu` Weaver) | — (covers all text, prefix-cache, speculative, and vision scenarios for `Qwen3.8-27B` and `Inkling-2-Mini`) |
| `llama.cpp` | `244640b` / `fa9f928` (`b12731+`) | `UD-Q4_K_M` GGUF (`+mmproj-BF16`) | `FP16` KV / `FP32` GDN | `Q8_0` GGUF (`--spec-draft-n-max 7`) | No DFlash2 for `inkling2_loop`; cannot rewind GDN state on mid-turn branches |
| `mlx-lm` | `6fe0ce4` | MLX `Q4G64` (`15.0 GiB` VLM) | `BF16` KV / `BF16` GDN | Unsupported | No DFlash2 (hybrid `ArraysCache` non-trimmable); no `image_url` VLM; no `inkling2_loop` |
| `mlx-dspark` | `61feb25` (`0.21.3` + `mlx-vlm 0.8.1`) | MLX `Q4G64` (`15.0 GiB` VLM) | `BF16` KV / `BF16` GDN | Shared `DFlash2-BF16` (4-bit quantized by default, `--max-draft 7`) | No `image_url` VLM; `+dflash2` is single-lane (`--max-batch 1`); `0.21.3` `+dflash2` regresses on `inkling2_loop` at `conc > 1` |
| `uzu` | `f6662f7` (`0.7.5`) | Mirai 4-bit `fwht32` (`13.5 GiB`, text-only) | `BF16` KV / `FP32` GDN | Bundled 4-bit Hadamard + Weaver (`16`-node M5 / `8`-node M2U) | Omitted from `conc = 8` (single `Mutex<ChatSession>` serializes HTTP); no `image_url` VLM; no `inkling2_loop` |
| `splash` | `d40c250` (`1.7.3`) | MLX `Q4G64` (shared with `genie` on both `Qwen3.8-27B` and `Inkling-2-Mini`) | Default `INT8` KV / `auto` W4A8 (`BF16` KV / `BF16` act under `splash+dflash2 (genie config)`) | Shared `DFlash2-BF16` (always-on, `--verify-rows auto`) | Always-on DFlash2 (no baseline arm); benchmarked on Apple M5 Max (`apple10` / Metal 4) |
| `strata` | `4560d0379` (`v0.2.23`, `strata-inkling 0.1.70`) | Proprietary `.strt` (`Inkling-2-Mini` only: `SQv2-20` / `M5 EXACT` / `M5 FAST`) | `FP16` KV default (`FP8` KV under `M5 FAST`) | Bundled DFlash2 under `M5 FAST` (`INT8 + FP8 KV + Q8/SF4`, lossy `15.0%` greedy match) | `Inkling-2-Mini` only (proprietary `.strt` format); no `Qwen3.8-27B`; no cross-request radix prefix cache |

#### Reproduce All Suites (Prepare Models, Build Engines & Run)

The single self-contained script below builds `genie`, downloads and caches all target checkpoints and DFlash2 drafters into `$BENCH_HOME/models/`, clones and builds all rival engines into `$BENCH_HOME/engines/` (pinned to the tested commits above), and executes every factory and config-aligned benchmark leg reported in the tables below. Set `RUN_SPLASH=0` on non-Metal-4 hosts (Apple7/8/9, such as M2 Ultra):

<details>
<summary>Show full reproduction script (Qwen3.8-27B + Inkling-2-Mini across all engines)</summary>

```bash
#!/usr/bin/env bash
set -euo pipefail

BENCH_HOME="${BENCH_HOME:-$HOME/.cache/genie-bench}"
RUN_SPLASH="${RUN_SPLASH:-1}"              # Set RUN_SPLASH=0 on M1-M4 (non-Metal-4 hosts)
RUN_STRATA="${RUN_STRATA:-${RUN_SPLASH}}"  # Set RUN_STRATA=1 to include Strata (.strata) on Inkling-2-Mini
BENCH="python3 tools/bench/run.py --home ${BENCH_HOME}"

# ---------------------------------------------------------------------------
# 0. Build genie + prepare all models, DFlash2 drafters, and rival engines
# ---------------------------------------------------------------------------
make build

PREPARE_ENGINES="genie,llama.cpp,mlx-lm,mlx-dspark,uzu"
PIN_FLAGS=(
  --pin llama.cpp=244640b
  --pin mlx-lm=6fe0ce4
  --pin mlx-dspark=61feb25
  --pin uzu=f6662f7
)
if [[ "${RUN_SPLASH}" == "1" ]]; then
  PREPARE_ENGINES="${PREPARE_ENGINES},splash"
  PIN_FLAGS+=(--pin splash=d40c250)
fi
if [[ "${RUN_STRATA}" == "1" ]]; then
  PREPARE_ENGINES="${PREPARE_ENGINES},strata"
  PIN_FLAGS+=(--pin strata=4560d0379)
fi

${BENCH} \
  --models qwen3.8-27b,inkling-2-mini \
  --engines "${PREPARE_ENGINES}" \
  --suites prefill,decode,concurrent,multiturn,vision,vision_concurrent \
  --speculative-mode both \
  "${PIN_FLAGS[@]}" \
  --prepare-only

# Shared Inkling-2-Mini checkpoint + shared BF16 DFlash2 drafter
# (`incoai/Inkling-2-Mini-DFlash2`) used 1:1 across genie, splash, and
# mlx-dspark. Override INKLING_MLX to benchmark a custom dynamic checkpoint
# (such as `gpustack/Inkling-2-Mini-MLX-4bit-dynamic`), or override
# INKLING_DFLASH2_GENIE for genie's optional compact FP8 e4m3 drafter.
if [[ -z "${INKLING_MLX:-}" ]]; then
  if [[ -d "${BENCH_HOME}/models/inkling-2-mini/mlx-q4-dynamic" ]]; then
    INKLING_MLX="${BENCH_HOME}/models/inkling-2-mini/mlx-q4-dynamic"
  else
    INKLING_MLX="${BENCH_HOME}/models/inkling-2-mini/mlx"
  fi
fi
INKLING_DFLASH2_BF16="${BENCH_HOME}/models/inkling-2-mini/dflash2-bf16"
INKLING_DFLASH2_GENIE="${INKLING_DFLASH2_GENIE:-${INKLING_DFLASH2_BF16}}"

RUN_FLAGS=(--no-update --skip-build --align-concurrency --force-drafter)

# ---------------------------------------------------------------------------
# 1. Qwen3.8-27B (4-bit) — Factory Defaults + Leveled Comparisons
# ---------------------------------------------------------------------------
# 1a. Text baseline & +dflash2 (Prefix Cache OFF, conc = 2, 4, 8)
${BENCH} --model qwen3.8-27b --engines genie,llama.cpp,mlx-lm,mlx-dspark \
  --speculative-mode both --suites prefill,decode,concurrent --concurrencies 2,4,8 \
  --prefix-cache off --genie-kv-format bf16 --genie-activation-format bf16 "${RUN_FLAGS[@]}"

# 1b. Multi-turn prefix similarity 0/20/50/80% (Prefix Cache ON, conc = 8)
${BENCH} --model qwen3.8-27b --engines genie \
  --speculative-mode both --suites multiturn --concurrencies 8 \
  --prefix-cache on --genie-kv-format bf16 --genie-activation-format bf16 "${RUN_FLAGS[@]}"
${BENCH} --model qwen3.8-27b --engines llama.cpp,mlx-lm,mlx-dspark \
  --speculative-mode off --suites multiturn --concurrencies 8 \
  --prefix-cache on "${RUN_FLAGS[@]}"

# 1c. Same-model PK on uzu checkpoint (trymirai/Qwen3.8-27B-M, Prefix Cache OFF, pure GPU)
${BENCH} --model qwen3.8-27b --engines uzu --speculative-mode on \
  --suites prefill,decode --prefix-cache off "${RUN_FLAGS[@]}"
${BENCH} --model qwen3.8-27b --engines genie --speculative-mode both \
  --model-dir "genie=${BENCH_HOME}/models/qwen3.8-27b/uzu" \
  --draft-dir "genie=${BENCH_HOME}/models/qwen3.8-27b/dflash2-bf16" \
  --suites prefill,decode,concurrent --concurrencies 2,4,8 \
  --prefix-cache off --genie-kv-format bf16 --genie-activation-format bf16 \
  --genie-no-ane-accelerate "${RUN_FLAGS[@]}"

# 1d. Multimodal Vision (1024x1024, cold 1x-8x & multi-turn reuse)
${BENCH} --model qwen3.8-27b --engines genie,llama.cpp --speculative-mode both \
  --suites vision,vision_concurrent --concurrencies 2,4,8 \
  --prefix-cache on --genie-kv-format bf16 --genie-activation-format bf16 "${RUN_FLAGS[@]}"

if [[ "${RUN_SPLASH}" == "1" ]]; then
  QWEN_MLX="${BENCH_HOME}/models/qwen3.8-27b/mlx"
  # genie (splash config): int8 KV + int8 W4A8 activations + int8 cached GDN state
  ${BENCH} --model qwen3.8-27b --engines genie --speculative-mode both \
    --suites prefill,decode,concurrent --concurrencies 2,4,8 \
    --prefix-cache off --genie-kv-format int8 --genie-activation-format int8 \
    --genie-cached-state-format int8 "${RUN_FLAGS[@]}"
  ${BENCH} --model qwen3.8-27b --engines genie --speculative-mode both \
    --suites multiturn --concurrencies 8 \
    --prefix-cache on --genie-kv-format int8 --genie-activation-format int8 \
    --genie-cached-state-format int8 "${RUN_FLAGS[@]}"
  ${BENCH} --model qwen3.8-27b --engines genie --speculative-mode on \
    --suites vision,vision_concurrent --concurrencies 2,4,8 \
    --prefix-cache on --genie-kv-format int8 --genie-activation-format int8 \
    --genie-cached-state-format int8 "${RUN_FLAGS[@]}"

  # splash factory (shared MLX 4-bit checkpoint)
  ${BENCH} --model qwen3.8-27b --engines splash --speculative-mode on \
    --model-dir "splash=${QWEN_MLX}" \
    --suites prefill,decode,concurrent --concurrencies 2,4,8 --prefix-cache off "${RUN_FLAGS[@]}"
  ${BENCH} --model qwen3.8-27b --engines splash --speculative-mode on \
    --model-dir "splash=${QWEN_MLX}" \
    --suites multiturn --concurrencies 8 --prefix-cache on "${RUN_FLAGS[@]}"
  ${BENCH} --model qwen3.8-27b --engines splash --speculative-mode on \
    --model-dir "splash=${QWEN_MLX}" \
    --suites vision,vision_concurrent --concurrencies 2,4,8 --prefix-cache on "${RUN_FLAGS[@]}"

  # splash (genie config): bf16 KV / fp32 state / bf16 act / verify-rows all / GPU-only
  ${BENCH} --model qwen3.8-27b --engines splash --speculative-mode on \
    --model-dir "splash=${QWEN_MLX}" --splash-aligned --splash-disable-ane \
    --suites prefill,decode,concurrent --concurrencies 2,4,8 --prefix-cache off "${RUN_FLAGS[@]}"
  ${BENCH} --model qwen3.8-27b --engines splash --speculative-mode on \
    --model-dir "splash=${QWEN_MLX}" --splash-aligned --splash-disable-ane \
    --suites multiturn --concurrencies 8 --prefix-cache on "${RUN_FLAGS[@]}"
  ${BENCH} --model qwen3.8-27b --engines splash --speculative-mode on \
    --model-dir "splash=${QWEN_MLX}" --splash-aligned --splash-disable-ane \
    --suites vision,vision_concurrent --concurrencies 2,4,8 --prefix-cache on "${RUN_FLAGS[@]}"
fi

# ---------------------------------------------------------------------------
# 2. Inkling-2-Mini (4-bit Looped MoE) — Factory Defaults + Leveled Comparisons
# ---------------------------------------------------------------------------
# 2a. genie factory (text, multi-turn, vision)
${BENCH} --model inkling-2-mini --engines genie --speculative-mode both \
  --model-dir "genie=${INKLING_MLX}" --draft-dir "genie=${INKLING_DFLASH2_GENIE}" \
  --suites prefill,decode,concurrent --concurrencies 2,4,8 \
  --prefix-cache off --genie-kv-format bf16 --genie-activation-format bf16 "${RUN_FLAGS[@]}"
${BENCH} --model inkling-2-mini --engines genie --speculative-mode both \
  --model-dir "genie=${INKLING_MLX}" --draft-dir "genie=${INKLING_DFLASH2_GENIE}" \
  --suites multiturn --concurrencies 8 \
  --prefix-cache on --genie-kv-format bf16 --genie-activation-format bf16 "${RUN_FLAGS[@]}"
${BENCH} --model inkling-2-mini --engines genie --speculative-mode both \
  --model-dir "genie=${INKLING_MLX}" --draft-dir "genie=${INKLING_DFLASH2_GENIE}" \
  --suites vision,vision_concurrent --concurrencies 2,4,8 \
  --prefix-cache on --genie-kv-format bf16 --genie-activation-format bf16 "${RUN_FLAGS[@]}"

# 2b. mlx-dspark & llama.cpp factory (text, multi-turn, llama.cpp vision)
${BENCH} --model inkling-2-mini --engines mlx-dspark,llama.cpp --speculative-mode both \
  --model-dir "mlx-dspark=${INKLING_MLX}" --draft-dir "mlx-dspark=${INKLING_DFLASH2_BF16}" \
  --suites prefill,decode,concurrent --concurrencies 2,4,8 --prefix-cache off "${RUN_FLAGS[@]}"
${BENCH} --model inkling-2-mini --engines mlx-dspark,llama.cpp --speculative-mode off \
  --model-dir "mlx-dspark=${INKLING_MLX}" --suites multiturn --concurrencies 8 \
  --prefix-cache on "${RUN_FLAGS[@]}"
${BENCH} --model inkling-2-mini --engines llama.cpp --speculative-mode off \
  --suites vision,vision_concurrent --concurrencies 2,4,8 --prefix-cache on "${RUN_FLAGS[@]}"

if [[ "${RUN_SPLASH}" == "1" ]]; then
  # genie (splash config)
  ${BENCH} --model inkling-2-mini --engines genie --speculative-mode both \
    --model-dir "genie=${INKLING_MLX}" --draft-dir "genie=${INKLING_DFLASH2_GENIE}" \
    --suites prefill,decode,concurrent --concurrencies 2,4,8 \
    --prefix-cache off --genie-kv-format int8 --genie-activation-format int8 "${RUN_FLAGS[@]}"
  ${BENCH} --model inkling-2-mini --engines genie --speculative-mode both \
    --model-dir "genie=${INKLING_MLX}" --draft-dir "genie=${INKLING_DFLASH2_GENIE}" \
    --suites multiturn --concurrencies 8 \
    --prefix-cache on --genie-kv-format int8 --genie-activation-format int8 "${RUN_FLAGS[@]}"
  ${BENCH} --model inkling-2-mini --engines genie --speculative-mode on \
    --model-dir "genie=${INKLING_MLX}" --draft-dir "genie=${INKLING_DFLASH2_GENIE}" \
    --suites vision,vision_concurrent --concurrencies 2,4,8 \
    --prefix-cache on --genie-kv-format int8 --genie-activation-format int8 "${RUN_FLAGS[@]}"

  # splash factory & splash (genie config)
  for EXTRA in "" "--splash-aligned"; do
    # shellcheck disable=SC2086
    ${BENCH} --model inkling-2-mini --engines splash --speculative-mode on \
      --model-dir "splash=${INKLING_MLX}" --draft-dir "splash=${INKLING_DFLASH2_BF16}" \
      ${EXTRA} --suites prefill,decode,concurrent --concurrencies 2,4,8 --prefix-cache off "${RUN_FLAGS[@]}"
    # shellcheck disable=SC2086
    ${BENCH} --model inkling-2-mini --engines splash --speculative-mode on \
      --model-dir "splash=${INKLING_MLX}" --draft-dir "splash=${INKLING_DFLASH2_BF16}" \
      ${EXTRA} --suites multiturn --concurrencies 8 --prefix-cache on "${RUN_FLAGS[@]}"
    # shellcheck disable=SC2086
    ${BENCH} --model inkling-2-mini --engines splash --speculative-mode on \
      --model-dir "splash=${INKLING_MLX}" --draft-dir "splash=${INKLING_DFLASH2_BF16}" \
      ${EXTRA} --suites vision,vision_concurrent --concurrencies 2,4,8 --prefix-cache on "${RUN_FLAGS[@]}"
  done
fi

if [[ "${RUN_STRATA}" == "1" ]]; then
  # strata (.strata SQv2-20 default; add M5 EXACT and lossy M5 FAST + DFlash2 on Apple M5 Max)
  STRATA_EXACT_PRESETS=(default)
  if [[ "${RUN_SPLASH}" == "1" ]]; then
    STRATA_EXACT_PRESETS+=(m5-exact)
  fi
  for PRESET in "${STRATA_EXACT_PRESETS[@]}"; do
    ${BENCH} --model inkling-2-mini --engines strata --strata-preset "${PRESET}" \
      --speculative-mode off --suites prefill,decode,concurrent --concurrencies 2,4,8 \
      --prefix-cache off "${RUN_FLAGS[@]}"
    ${BENCH} --model inkling-2-mini --engines strata --strata-preset "${PRESET}" \
      --speculative-mode off --suites multiturn --concurrencies 8 --prefix-cache on "${RUN_FLAGS[@]}"
    ${BENCH} --model inkling-2-mini --engines strata --strata-preset "${PRESET}" \
      --speculative-mode off --suites vision,vision_concurrent --concurrencies 2,4,8 \
      --prefix-cache on "${RUN_FLAGS[@]}"
  done
  if [[ "${RUN_SPLASH}" == "1" ]]; then
    ${BENCH} --model inkling-2-mini --engines strata --strata-preset m5-fast \
      --speculative-mode on --suites prefill,decode,concurrent --concurrencies 2,4,8 \
      --prefix-cache off "${RUN_FLAGS[@]}"
    ${BENCH} --model inkling-2-mini --engines strata --strata-preset m5-fast \
      --speculative-mode on --suites multiturn --concurrencies 8 --prefix-cache on "${RUN_FLAGS[@]}"
    ${BENCH} --model inkling-2-mini --engines strata --strata-preset m5-fast \
      --speculative-mode on --suites vision,vision_concurrent --concurrencies 2,4,8 \
      --prefix-cache on "${RUN_FLAGS[@]}"
  fi
fi
```

</details>

#### Optional: InferenceX AgentX Long-Horizon Coding Replay (`--agentx`)

Enable `--agentx` to replay SemiAnalysis / InferenceX multi-turn coding traces (`semianalysis_cc_traces_weka_062126`) with subagent branches via `agentx-harness` (`uv tool run --from agentx-harness agentx`). When `--agentx` is enabled without `--suites`, `tools/bench/run.py` runs only the `agentx` suite, enables RAM prefix caching, and raises the default server `--context` to `131072`:

```bash
# Official submission-valid AgentX run (>= 900s steady-state floor, RAM + SSD cold tier)
python3 tools/bench/run.py --model qwen3.8-27b --engines genie \
  --speculative-mode on --agentx --agentx-duration 900 --agentx-concurrency 2 \
  --genie-kv-format int8 --genie-prefix-cache-cold --genie-prefix-cache-disk-quota 8g \
  --align-concurrency --skip-build --no-update

# Short local verification probe (< 900s automatically passes --unsafe-override)
python3 tools/bench/run.py --model inkling-2-mini --engines genie \
  --speculative-mode on --agentx --agentx-duration 180 --agentx-concurrency 2 \
  --genie-kv-format int8 --align-concurrency --skip-build --no-update
```

---

### Apple M5 Max (64 GiB Unified Memory, 40 GPU Cores)

![Qwen3.8-27B (4-bit) Dual-Chip Benchmark — Apple M5 Max & M2 Ultra](./assets/diagrams/bench-qwen3.8-27b.svg)

#### 1. Qwen3.8-27B (4-bit) — Baseline, Prefix Cache OFF, `conc = 8`

| Engine | Config Basis | Prefill 512 (`tok/s` / `ms`) | Prefill 2048 (`tok/s` / `ms`) | Decode 1× (`tok/s`) | 2× / 4× / 8× Total (`tok/s`) | Peak RSS (`GiB`) | Greedy Match |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie`** | factory (`bf16` KV / `bf16` act) | `916.2` / `1017` | `922.8` / `3888` | `31.05` | **`55.25`** / **`92.78`** / **`151.19`** | `17.19` | `100.0%` |
| **`genie (splash config)`** | `int8` KV / `int8` W4A8 act | **`1,579.1`** / **`590`** | **`1,213.4`** / **`2957`** | `30.53` | `47.94` / `76.73` / `135.22` | **`3.55`** (mmap) | `100.0%` |
| `mlx-dspark` | factory (`bf16` KV, `--max-batch 8`) | `736.0` / `1266` | `773.1` / `4641` | **`33.33`** | `48.72` / `72.04` / `83.80` | `14.59` | `100.0%` |
| `mlx-lm` | factory (`bf16` KV) | `841.5` / `1108` | `722.0` / `4969` | `30.57` | `48.61` / `72.30` / `84.88` | `14.55` | `100.0%` |
| `llama.cpp` | factory (`f16` KV, `-np 8`) | `492.5` / `1494` | `547.4` / `5298` | `27.41` | `34.30` / `62.06` / `100.29` | `24.49` | `100.0%` |

#### 2. Qwen3.8-27B (4-bit) — Multi-Turn Prefix Similarity, Prefix Cache ON, `conc = 8`

Turn-2 prefill throughput on `~3900`-token branching prompts sharing `0%`–`80%` prefix (`1×` / `8×` total `tok/s`). Both baseline and `+dflash2` arms are reported for `genie` so `+dflash2` comparisons against `splash+dflash2` are strictly 1:1 on the same checkpoint and `BF16` drafter. `mlx-dspark` and `llama.cpp` are benchmarked in baseline mode for `conc = 8` multi-turn (`mlx-dspark+dflash2` is single-lane `--max-batch 1` and cannot batch `8×`, and `llama.cpp` cannot rewind GDN state on mid-turn branches regardless of drafter):

| Engine | Config Basis | 0% Cold (`1×` / `8×`) | 20% Sim (`1×` / `8×`) | 50% Sim (`1×` / `8×`) | 80% Sim (`1×` / `8×`) | 80% 8× Wall | Peak RSS (`GiB`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie (splash config)`** | `int8` KV / `int8` W4A8 act / `int8` cached state | **`1,392.5`** / `1,126.4` | `1,189.3` / `1,109.0` | `1,468.9` / `1,433.3` | `3,805.2` / **`4,030.4`** | **`8.2 s`** | `10.68` |
| **`genie+dflash2 (splash config)`** | `int8` KV / `int8` W4A8 act / `int8` cached state | `1,158.1` / `1,148.3` | **`1,276.0`** / `1,245.9` | **`1,813.9`** / `1,857.8` | **`4,316.8`** / `3,921.2` | `8.4 s` | `8.46` |
| `splash+dflash2` | factory (`int8` KV / `int8` cached states) | `1,182.3` / **`1,176.3`** | `1,157.0` / **`1,321.9`** | `1,146.6` / **`2,002.0`** | `983.0` / `3,607.4` | `9.2 s` | **`3.56`** (mmap) |
| **`genie+dflash2`** | factory (`bf16` KV / RAM radix) | `725.2` / `722.3` | `847.1` / `839.8` | `1,329.2` / `1,317.2` | `2,889.3` / `2,773.9` | `11.9 s` | `22.97` |
| **`genie`** | factory (`bf16` KV / RAM radix) | `748.7` / `699.1` | `852.0` / `862.5` | `1,349.9` / `1,328.2` | `2,917.6` / `2,749.0` | `12.1 s` | `21.73` |
| `splash+dflash2 (genie config)` | `bf16` KV / `exact` cached states / GPU | `782.7` / `756.1` | `823.1` / `944.0` | `811.9` / `1,398.8` | `816.0` / `2,505.4` | `13.2 s` | `13.01` |
| `mlx-dspark` | factory (`bf16` KV, 8192 rungs) | `766.9` / `771.5` | `768.0` / `772.2` | `772.3` / `770.0` | `769.0` / `773.7` | `42.8 s` | `14.61` |
| `mlx-lm` | factory (`bf16` KV, 10 LRU slots) | `625.4` / `703.0` | `709.0` / `725.1` | `715.3` / `726.6` | `714.4` / `726.5` | `45.6 s` | `14.53` |
| `llama.cpp` | factory (`f16` KV, `-cram 8192`) | `468.9` / `445.3` | `464.9` / `442.2` | `463.7` / `437.8` | `463.3` / `449.1` | `59.2 s` | `34.69` |

#### 3. Qwen3.8-27B (4-bit) — Speculative Decoding (`+dflash2`), Prefix Cache OFF, `conc = 8`

| Engine | Config Basis | Prefill 512 (`tok/s` / `ms`) | Prefill 2048 (`tok/s` / `ms`) | Decode 1× (`tok/s`) | 2× / 4× / 8× Total (`tok/s`) | Peak RSS (`GiB`) | Greedy Match |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie+dflash2`** | factory (`bf16` KV / `bf16` act) | `945.1` / `986` | `939.7` / `3818` | **`78.72`** (`2.54×`) | `116.56` / `162.91` / `216.56` | `18.96` | `100.0%` |
| **`genie+dflash2 (splash config)`** | `int8` KV / `int8` W4A8 act | `1,159.1` / `804` | **`1,205.1`** / **`2977`** | `73.07` (`2.39×`) | `123.74` / `191.20` / **`275.00`** | **`3.01`** (mmap) | `100.0%` |
| `splash+dflash2` | factory (`int8` KV / `auto` W4A8 / `auto` rows) | **`1,502.5`** / **`620`** | `1,190.4` / `3014` | `69.27` | **`128.53`** / **`194.71`** / `265.46` | `4.68` (mmap) | `100.0%` |
| `splash+dflash2 (genie config)` | `bf16` KV / `bf16` act / `all` rows / GPU | `803.1` / `1160` | `839.2` / `4276` | `73.55` | `117.49` / `162.83` / `236.51` | `3.39` (mmap) | `100.0%` |
| `llama.cpp+dflash2` | factory (`f16` KV, `Q8_0` drafter) | `441.8` / `1666` | `453.6` / `6393` | `46.16` (`1.68×`) | `63.81` / `56.59` / `69.50` | `28.22` | `100.0%` |
| `mlx-dspark+dflash2` | factory (`bf16` KV, 4-bit drafter) | `759.9` / `1227` | `788.8` / `4549` | `35.05` (`1.05×`) | `42.71` / `43.20` / `42.53` | `14.92` | `100.0%` |

#### 4. Qwen3.8-27B — Same-Model PK on `uzu` Checkpoint (`trymirai/Qwen3.8-27B-M`), Prefix Cache OFF, `conc = 1`

`genie` natively supports `uzu` Block-32 Hadamard weights, so both engines load the exact same `trymirai/Qwen3.8-27B-M` checkpoint directory (`bf16` KV / `bf16` act / `fp32` GDN / pure GPU); `genie+dflash2 (uzu config)` pairs the shared `dflash2-bf16` drafter and `genie+dflash2 (uzu bundled)` loads the checkpoint's bundled 4-bit Weaver speculator directly:

| Engine | Config Basis | Prefill 512 (`tok/s` / `ms`) | Prefill 2048 (`tok/s` / `ms`) | Decode 1× (`tok/s`) | 2× / 4× / 8× Total (`tok/s`) | Peak RSS (`GiB`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **`genie+dflash2 (uzu config)`** | `uzu` checkpoint + DFlash2-BF16 (`bf16`, GPU) | `1,652.8` / `538` | `1,267.4` / `2797` | `92.06` (`3.23×`) | **`139.67`** / **`208.41`** / **`300.44`** | `4.58` |
| **`genie+dflash2 (uzu bundled)`** | `uzu` checkpoint + bundled 4-bit Weaver (`bf16`, GPU) | **`1,669.2`** / **`533`** | **`1,648.6`** / **`2150`** | `84.94` (`2.98×`) | `49.24` / `83.62` / `132.92` | `3.02` |
| `uzu` | factory (`uzu` checkpoint + bundled `16`-node spec) | `1,457.7` / `639` | `1,643.3` / `2183` | **`93.02`** | — (single Mutex) | `15.00` |
| `genie (uzu config)` | `uzu` checkpoint baseline (`bf16`, no spec) | `1,060.8` / `838` | `1,184.1` / `2994` | `28.48` | `47.77` / `86.65` / `151.66` | **`2.84`** |

#### 5. Qwen3.8-27B (4-bit) — Multimodal Vision (`1024×1024`, Cold Different Images & Multi-Turn Reuse)

`max_tokens = 64`, `temperature = 0`, `ctx = 8192` (`genie` and `splash` share the exact same MLX 4-bit VLM directory; `llama.cpp` uses `UD-Q4_K_M.gguf` + `mmproj-BF16.gguf`; `mlx-lm`, `mlx-dspark`, and `uzu` lack `image_url` support):

| Engine | Config Basis | Cold `1×` TTFT | Cold `1×` Decode (`tok/s`) | Cold `2×` (`p50` / `agg` / `wall`) | Cold `4×` (`p50` / `agg` / `wall`) | Cold `8×` (`p50` / `agg` / `wall`) | Reuse `1×` T2 (`8×` Reuse `agg`) | Peak RSS (`GiB`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie`** | factory (`bf16` KV / `bf16` act) | `1,534 ms` | `30.26` | `2,439 ms` / `23.6` / `5.4 s` | `4,106 ms` / `28.5` / `9.0 s` | `7,772 ms` / `30.9` / `16.6 s` | `134 ms` (`133.8 tok/s`) | `21.14` |
| **`genie+dflash2`** | factory (`bf16` KV / `bf16` act) | `1,784 ms` | `74.86` | `2,620 ms` / `27.9` / `4.6 s` | `4,485 ms` / `31.1` / `8.2 s` | `8,174 ms` / `32.4` / `15.8 s` | `145 ms` (`212.5 tok/s`) | `22.72` |
| **`genie+dflash2 (splash config)`** | `int8` KV / `int8` W4A8 act / `int8` cached state | `1,297 ms` (`1,014 ms` @ `c=4`) | `64.87` | **`1,673 ms`** / **`39.3`** / **`3.2 s`** | **`3,140 ms`** / **`44.4`** / **`5.8 s`** | **`5,833 ms`** / **`46.3`** / **`11.1 s`** | `120 ms` (`291.5 tok/s`) | `6.01` |
| `splash+dflash2` | factory (`int8` KV / `auto` W4A8) | `1,264 ms` | `72.84` | `2,238 ms` / `32.0` / `4.0 s` | `4,227 ms` / `32.2` / `8.0 s` | `8,268 ms` / `31.7` / `16.2 s` | `156 ms` (`261.0 tok/s`) | `5.15` (mmap) |
| `splash+dflash2 (genie config)` | `bf16` KV / `bf16` act / GPU | **`1,073 ms`** | **`92.65`** | `1,972 ms` / `37.2` / `3.4 s` | `3,669 ms` / `37.6` / `6.8 s` | `7,015 ms` / `38.3` / `13.4 s` | **`115 ms`** (**`301.9 tok/s`**) | **`5.13`** (mmap) |
| `llama.cpp` | factory (`mmproj-BF16`, `f16` KV) | `2,250 ms` | `26.69` | `4,890 ms` / `14.5` / `8.8 s` | `9,366 ms` / `18.8` / `13.6 s` | `18,449 ms` / `22.0` / `23.3 s` | `542 ms` (`21.5 tok/s`) | `33.20` |
| `llama.cpp+dflash2` | factory (`mmproj-BF16`, `Q8_0` drafter) | `2,721 ms` | `44.02` | `5,104 ms` / `17.5` / `7.3 s` | `9,814 ms` / `17.4` / `14.7 s` | `19,308 ms` / `19.6` / `26.1 s` | `549 ms` (`20.4 tok/s`) | `37.38` |

---

### Apple M2 Ultra (192 GiB Unified Memory, 76 GPU Cores)

#### 1. Qwen3.8-27B (4-bit) — Baseline, Prefix Cache OFF, `conc = 8`

| Engine | Config Basis | Prefill 512 (`tok/s` / `ms`) | Prefill 2048 (`tok/s` / `ms`) | Decode 1× (`tok/s`) | 2× / 4× / 8× Total (`tok/s`) | Peak RSS (`GiB`) | Greedy Match |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie`** | factory (`bf16` KV / `bf16` act) | **`329.4`** / **`2829`** | **`330.9`** / **`10843`** | `33.74` | `37.21` / **`65.48`** / **`100.85`** | `17.52` | `100.0%` |
| `mlx-dspark` | factory (`bf16` KV, `--max-batch 8`) | `257.9` / `3614` | `282.0` / `12722` | **`35.13`** | `39.06` / `44.15` / `78.42` | `14.54` | `100.0%` |
| `mlx-lm` | factory (`bf16` KV) | `215.8` / `4319` | `224.7` / `15972` | `31.13` | **`39.91`** / `46.45` / `50.52` | **`14.50`** | `100.0%` |
| `llama.cpp` | factory (`f16` KV, `-np 8`) | `191.2` / `3850` | `208.0` / `13942` | `25.78` | `28.36` / `51.27` / `83.86` | `24.49` | `100.0%` |

#### 2. Qwen3.8-27B (4-bit) — Multi-Turn Prefix Similarity, Prefix Cache ON, `conc = 8`

| Engine | Config Basis | 0% Cold (`1×` / `8×`) | 20% Sim (`1×` / `8×`) | 50% Sim (`1×` / `8×`) | 80% Sim (`1×` / `8×`) | 80% 8× Wall | Peak RSS (`GiB`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie`** | factory (`bf16` KV / RAM radix) | **`338.9`** / **`338.0`** | **`397.2`** / **`396.0`** | **`604.8`** / **`597.4`** | **`1,352.1`** / **`1,355.9`** | **`24.4 s`** | `28.00` |
| **`genie+dflash2`** | factory (`bf16` KV / RAM radix) | `332.3` / `333.3` | `391.5` / `389.6` | `590.6` / `584.9` | `1,318.6` / `1,327.4` | `25.0 s` | `29.77` |
| `mlx-dspark` | factory (`bf16` KV, 8192 rungs) | `289.4` / `290.4` | `283.6` / `288.4` | `291.7` / `287.0` | `284.5` / `288.4` | `114.9 s` | `14.53` |
| `llama.cpp` | factory (`f16` KV, `-cram 8192`) | `212.3` / `204.7` | `209.4` / `203.3` | `209.5` / `204.7` | `209.6` / `208.0` | `127.7 s` | `33.26` |
| `mlx-lm` | factory (`bf16` KV, 10 LRU slots) | `223.3` / `224.6` | `223.2` / `224.7` | `223.3` / `224.7` | `225.7` / `228.4` | `145.1 s` | **`14.51`** |

#### 3. Qwen3.8-27B (4-bit) — Speculative Decoding (`+dflash2`), Prefix Cache OFF, `conc = 8`

| Engine | Config Basis | Prefill 512 (`tok/s`) | Prefill 2048 (`tok/s`) | Decode 1× (`tok/s`) | 2× / 4× / 8× Total (`tok/s`) | Peak RSS (`GiB`) | Greedy Match |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie+dflash2`** | factory (`bf16` KV / `bf16` act) | **`333.6`** | **`332.1`** | **`61.96`** (`1.84×`) | **`72.11`** / **`59.20`** / **`86.16`** | `19.29` | `100.0%` |
| `mlx-dspark+dflash2` | factory (`bf16` KV, 4-bit drafter) | `268.0` | `285.1` | `47.33` (`1.35×`) | `49.83` / `50.46` / `48.28` | **`14.87`** | `100.0%` |
| `llama.cpp+dflash2` | factory (`f16` KV, `Q8_0` drafter) | `187.0` | `202.3` | `40.20` (`1.56×`) | `51.45` / `51.95` / `55.21` | `28.22` | `100.0%` |

#### 4. Qwen3.8-27B — Same-Model PK on `uzu` Checkpoint (`trymirai/Qwen3.8-27B-M`), Prefix Cache OFF, `conc = 1`

| Engine | Config Basis | Prefill 512 (`tok/s` / `ms`) | Prefill 2048 (`tok/s` / `ms`) | Decode 1× (`tok/s`) | 2× / 4× / 8× Total (`tok/s`) | Peak RSS (`GiB`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **`genie+dflash2 (uzu config)`** | `uzu` checkpoint + DFlash2 (`bf16`, GPU) | **`317.6`** / **`2799`** | **`312.1`** / **`11359`** | **`73.85`** (`2.44×`) | **`72.58`** / **`67.53`** / `112.50` | `17.34` |
| `genie (uzu config)` | `uzu` checkpoint baseline (`bf16`, no spec) | `314.1` / `2830` | `311.4` / `11385` | `30.23` | `36.69` / `67.49` / **`112.81`** | `15.58` |
| `uzu` | factory (`uzu` checkpoint + bundled `8`-node spec) | `294.8` / `3162` | `293.8` / `12212` | `57.78` | — (single Mutex) | **`14.92`** |

#### 5. Qwen3.8-27B (4-bit) — Multimodal Vision (`1024×1024`, Cold Different Images & Multi-Turn Reuse)

| Engine | Config Basis | Cold `1×` TTFT | Cold `1×` Decode (`tok/s`) | Cold `2×` (`p50` / `agg` / `wall`) | Cold `4×` (`p50` / `agg` / `wall`) | Cold `8×` (`p50` / `agg` / `wall`) | Reuse `1×` T2 (`8×` Reuse `agg`) | Peak RSS (`GiB`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie`** | factory (`bf16` KV / `bf16` act) | `3,809 ms` | `32.26` | **`5,825 ms`** / `12.0` / `10.7 s` | **`10,183 ms`** / **`13.9`** / **`18.4 s`** | `18,352 ms` / **`15.2`** / **`33.7 s`** | `561 ms` (**`97.8 tok/s`**) | **`22.85`** |
| **`genie+dflash2`** | factory (`bf16` KV / `bf16` act) | **`3,809 ms`** | **`53.27`** | `5,855 ms` / **`13.4`** / **`9.6 s`** | `10,323 ms` / `13.6` / `18.8 s` | **`18,244 ms`** / `14.8` / `34.5 s` | `562 ms` (`97.4 tok/s`) | `24.94` |
| `llama.cpp` | factory (`mmproj-BF16`, `f16` KV) | `5,177 ms` | `25.68` | `9,919 ms` / `9.0` / `14.2 s` | `19,550 ms` / `10.6` / `24.2 s` | `38,641 ms` / `11.6` / `44.1 s` | **`535 ms`** (`11.7 tok/s`) | `32.70` |
| `llama.cpp+dflash2` | factory (`mmproj-BF16`, `Q8_0` drafter) | `5,298 ms` | `37.10` | `10,153 ms` / `9.9` / `12.9 s` | `20,007 ms` / `10.2` / `25.0 s` | `39,601 ms` / `10.6` / `48.3 s` | `546 ms` (`11.3 tok/s`) | `36.09` |

---

### Inkling-2-Mini (4-bit Looped MoE, `inkling2_loop`) — Apple M5 Max

![Inkling-2-Mini (4-bit Looped MoE) Dual-Chip Benchmark — Apple M5 Max & M2 Ultra](./assets/diagrams/bench-inkling2-mini.svg)

`Inkling-2-Mini` uses the exact same aligned text, multi-turn prefix-cache, continuous-batching `+dflash2`, and multimodal vision scenarios as `Qwen3.8-27B` (`ctx = 8192`, `temperature = 0`). `genie`, `splash`, and `mlx-dspark` share the exact same `mlx-vlm`-compatible `q4-dynamic` checkpoint (including the `BF16` vision tower) and the exact same unquantized **`BF16` DFlash2 drafter** (`incoai/Inkling-2-Mini-DFlash2`, `944 MiB`) across every primary table row and SVG chart card. `genie` additionally supports the compact **`FP8` (`e4m3`, `128×128` block-scale) drafter** (`gpustack/Inkling-2-Mini-MLX-4bit-dynamic/speculator`, `671 MiB`), reported explicitly as a separate optional row in Table 3 (`genie+dflash2 (FP8 drafter)`) rather than mixed into shared-`BF16` arms. `strata` (`strata-inkling 0.1.70`) runs its proprietary `.strt` format across three presets — `strata` default (`SQv2-20`) and `strata (M5 EXACT)` both preserve `100.0%` greedy agreement, whereas `strata+dflash2 (M5 FAST)` applies `INT8 + FP8 KV + Q8/SF4` quantization (`15.0%` greedy match — lossy). `llama.cpp` uses `UD-Q4_K_M` + `mmproj-BF16.gguf` (`-fa on`, no DFlash2 for `inkling2_loop`). `mlx-lm` and `uzu` do not support `inkling2_loop`.

#### 1. Inkling-2-Mini (4-bit) — Baseline, Prefix Cache OFF, `conc = 8`

| Engine | Config Basis | Prefill 512 (`tok/s` / `ms`) | Prefill 2048 (`tok/s` / `ms`) | Decode 1× (`tok/s`) | 2× / 4× / 8× Total (`tok/s`) | Peak RSS (`GiB`) | Greedy Match |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie`** | factory (`bf16` KV / `bf16` act) | `3,376.0` / `312` | `3,353.3` / `1250` | **`85.50`** | **`122.20`** / **`193.63`** / **`295.55`** | `16.01` | `100.0%` |
| **`genie (splash config)`** | `int8` KV / `int8` W4A8 act | **`3,623.4`** / **`291`** | **`3,521.4`** / **`1190`** | `72.74` | `115.71` / `185.68` / `284.18` | `16.01` | `100.0%` |
| `strata` | factory (`.strt` `SQv2-20`, `fp16` KV) | `1,960.6` / `579` | `2,199.0` / `2051` | `63.69` | `90.52` / `130.78` / `194.05` | **`7.26`** (mmap) | `100.0%` |
| `strata (M5 EXACT)` | `.strt` exact preset (`fp16` KV) | `1,988.5` / `595` | `1,529.2` / `3076` | `60.79` | `81.14` / `116.90` / `147.71` | `25.01` | `100.0%` |
| `mlx-dspark` | factory (`bf16` KV, `--max-batch 8`) | `1,657.7` / `636` | `1,565.2` / `2678` | `75.85` | `93.71` / `117.81` / `145.88` | `15.53` | `100.0%` |
| `llama.cpp` | factory (`f16` KV, `-np 8`) | `305.0` / `2413` | `377.4` / `7684` | `48.60` | `65.87` / `95.95` / `126.78` | `21.27` | `100.0%` |

#### 2. Inkling-2-Mini (4-bit) — Multi-Turn Prefix Similarity, Prefix Cache ON, `conc = 8`

| Engine | Config Basis | 0% Cold (`1×` / `8×`) | 20% Sim (`1×` / `8×`) | 50% Sim (`1×` / `8×`) | 80% Sim (`1×` / `8×`) | 80% 8× Wall | Peak RSS (`GiB`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie (splash config)`** | `int8` KV / `int8` W4A8 act / dual-pool radix | `3,029.2` / `3,061.5` | **`3,740.7`** / `3,650.7` | **`5,026.1`** / **`5,276.0`** | `10,378.3` / **`12,588.9`** | **`3.2 s`** | `15.80` |
| **`genie+dflash2 (splash config)`** | `int8` KV / `int8` W4A8 act / `BF16` drafter | `2,778.9` / `2,873.1` | `3,446.1` / `3,543.2` | `4,734.1` / `5,071.4` | `9,745.3` / `12,138.7` | `3.3 s` | `17.28` |
| **`genie`** | factory (`bf16` KV / dual-pool RAM radix) | **`3,324.1`** / **`3,165.5`** | `3,705.8` / **`3,654.0`** | `4,950.3` / `5,185.4` | **`11,067.0`** / `9,963.4` | `4.0 s` | `15.80` |
| **`genie+dflash2`** | factory (`bf16` KV / `BF16` drafter) | `2,817.6` / `2,902.5` | `3,556.5` / `3,618.0` | `4,838.8` / `5,128.7` | `10,592.6` / `9,868.6` | `4.1 s` | `16.95` |
| `splash+dflash2` | factory (`int8` KV / `auto` W4A8 / `BF16` drafter) | `2,544.4` / `2,580.8` | `2,518.6` / `2,943.5` | `2,525.4` / `4,305.8` | `2,535.5` / `8,246.3` | `4.9 s` | `8.17` (mmap) |
| `splash+dflash2 (genie config)` | `bf16` KV / `bf16` act / GPU / `BF16` drafter | `2,528.6` / `2,547.2` | `2,533.3` / `2,971.5` | `2,518.4` / `4,318.9` | `2,496.0` / `7,676.1` | `5.2 s` | `14.77` |
| `mlx-dspark` | factory (`bf16` KV, `--max-batch 8`) | `1,586.5` / `1,548.2` | `1,475.4` / `1,782.4` | `1,438.2` / `2,581.1` | `1,440.5` / `4,720.8` | `8.5 s` | `14.88` |
| `strata` | factory (`.strt` `SQv2-20`, no cross-req radix) | `2,037.0` / `1,065.5` | `1,926.2` / `1,037.0` | `1,871.8` / `1,013.6` | `1,823.4` / `978.1` | `43.9 s` | **`7.26`** (mmap) |
| `strata (M5 EXACT)` | `.strt` exact preset (no cross-req radix) | `1,776.6` / `939.4` | `1,768.2` / `858.9` | `1,785.2` / `959.8` | `1,799.4` / `961.6` | `46.4 s` | `25.01` |
| `strata+dflash2 (M5 FAST)` | `.strt` `INT8 + FP8 KV + Q8/SF4` (lossy) | `2,453.7` / `868.1` | `2,575.7` / `879.3` | `2,580.9` / `886.4` | `2,611.1` / `888.8` | `53.3 s` | `26.93` |
| `llama.cpp` | factory (`f16` KV, `-cram 8192`) | `356.5` / `344.6` | `368.7` / `351.8` | `360.4` / `347.2` | `362.8` / `356.5` | `74.5 s` | `30.63` |

#### 3. Inkling-2-Mini (4-bit) — Speculative Decoding (`+dflash2`), Prefix Cache OFF, `conc = 8`

| Engine | Config Basis | Prefill 512 (`tok/s` / `ms`) | Prefill 2048 (`tok/s` / `ms`) | Decode 1× (`tok/s`) | 2× / 4× / 8× Total (`tok/s`) | Peak RSS (`GiB`) | Greedy Match |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie+dflash2`** | factory (`bf16` KV / `bf16` act, shared `BF16` drafter) | `3,382.5` / `312` | `3,354.9` / `1249` | **`145.84`** (`1.71×`) | **`175.66`** / **`280.69`** / `421.33` | `16.48` | `100.0%` |
| **`genie+dflash2 (splash config)`** | `int8` KV / `int8` W4A8 act (shared `BF16` drafter) | **`3,557.6`** / **`297`** | **`3,436.7`** / **`1219`** | `120.33` (`1.65×`) | `167.02` / `270.66` / **`446.27`** | `16.48` | `100.0%` |
| **`genie+dflash2 (FP8 drafter)`** | optional `FP8 e4m3` drafter (`bf16` KV / `bf16` act) | `3,229.0` / `327` | `2,957.5` / `1417` | `136.17` (`1.74×`) | `169.06` / `268.18` / `403.24` | `16.71` | `100.0%` |
| `splash+dflash2` | factory (`int8` KV / `auto` W4A8, shared `BF16` drafter) | `2,241.8` / `471` | `2,319.2` / `1807` | `130.96` | `167.59` / `266.76` / `397.19` | **`2.97`** (mmap) | `100.0%` |
| `splash+dflash2 (genie config)` | `bf16` KV / `bf16` act / `all` rows / GPU (shared `BF16` drafter) | `3,353.1` / `315` | `2,473.2` / `1695` | `131.80` | `167.31` / `267.87` / `370.82` | `3.42` (mmap) | `100.0%` |
| `strata+dflash2 (M5 FAST)` | `.strt` `INT8 + FP8 KV + Q8/SF4` (lossy) | `2,471.0` / `511` | `2,820.2` / `1781` | `90.54` (`1.49×`) | `91.52` / `125.30` / `207.56` | `26.93` | `15.0%` (lossy) |
| `mlx-dspark+dflash2` | factory (`bf16` KV, 4-bit quantized drafter) | `1,188.3` / `888` | `1,517.1` / `2763` | `69.61` (`0.92×`) | `70.83` / `65.29` / `34.43` | `15.79` | `100.0%` |

#### 4. Inkling-2-Mini (4-bit) — Multimodal Vision (`1024×1024`, Cold Different Images & Multi-Turn Reuse)

| Engine | Config Basis | Cold `1×` TTFT | Cold `1×` Decode (`tok/s`) | Cold `2×` (`p50` / `agg` / `wall`) | Cold `4×` (`p50` / `agg` / `wall`) | Cold `8×` (`p50` / `agg` / `wall`) | Reuse `1×` T2 (`8×` Reuse `agg`) | Peak RSS (`GiB`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie`** | factory (`bf16` KV / dual-pool radix) | `297 ms` | `83.17` | **`552 ms`** / `81.7` / `1.6 s` | **`897 ms`** / `105.9` / `2.4 s` | **`1,599 ms`** / `124.0` / `4.1 s` | `97 ms` (`263.6 tok/s`) | `16.20` |
| **`genie+dflash2`** | factory (`bf16` KV / shared `BF16` drafter) | `300 ms` | `137.94` | `671 ms` / `98.5` / **`1.3 s`** | `1,249 ms` / `123.1` / `2.1 s` | `2,357 ms` / `141.4` / `3.6 s` | **`95 ms`** (**`497.6 tok/s`**) | `16.97` |
| **`genie+dflash2 (splash config)`** | `int8` KV / `int8` W4A8 act (shared `BF16` drafter) | **`284 ms`** | `124.40` | `646 ms` / **`98.9`** / **`1.3 s`** | `1,195 ms` / **`126.1`** / **`2.0 s`** | `2,221 ms` / **`145.6`** / **`3.5 s`** | **`95 ms`** (`425.9 tok/s`) | `17.14` |
| `splash+dflash2` | factory (`int8` KV / `auto` W4A8 / `BF16` drafter) | `311 ms` | `161.03` | `682 ms` / `82.2` / `1.6 s` | `1,251 ms` / `92.6` / `2.8 s` | `2,486 ms` / `97.4` / `5.3 s` | `119 ms` (`458.1 tok/s`) | **`4.18`** (mmap) |
| `splash+dflash2 (genie config)` | `bf16` KV / `bf16` act / GPU / `BF16` drafter | `310 ms` | **`176.35`** | `689 ms` / `79.7` / `1.6 s` | `1,380 ms` / `79.1` / `3.2 s` | `2,521 ms` / `96.0` / `5.3 s` | `118 ms` (`465.8 tok/s`) | `5.03` (mmap) |
| `llama.cpp` | factory (`mmproj-BF16`, `f16` KV) | `1,287 ms` | `47.73` | `2,259 ms` / `28.3` / `4.5 s` | `4,191 ms` / `35.0` / `7.2 s` | `7,787 ms` / `45.1` / `11.0 s` | `393 ms` (`44.8 tok/s`) | `32.19` |
| `strata+dflash2 (M5 FAST)` | `.strt` `INT8 + FP8 KV + Q8/SF4` (lossy) | `1,217 ms` | `35.20` | `2,624 ms` / `20.2` / `6.3 s` | `5,428 ms` / `20.1` / `12.7 s` | `9,014 ms` / `20.9` / `24.5 s` | `1,232 ms` (`19.1 tok/s`) | `26.93` |
| `strata` | factory (`.strt` `SQv2-20`) | `1,307 ms` | `29.63` | `2,932 ms` / `17.4` / `7.4 s` | `5,917 ms` / `19.1` / `13.4 s` | `10,744 ms` / `21.4` / `23.9 s` | `1,331 ms` (`18.9 tok/s`) | `7.26` (mmap) |
| `strata (M5 EXACT)` | `.strt` exact preset | `1,320 ms` | `29.24` | `2,685 ms` / `19.4` / `6.6 s` | `5,422 ms` / `20.4` / `12.6 s` | `10,685 ms` / `21.0` / `24.4 s` | `1,327 ms` (`19.5 tok/s`) | `25.01` |

---

### Inkling-2-Mini (4-bit Looped MoE, `inkling2_loop`) — Apple M2 Ultra

#### 1. Inkling-2-Mini (4-bit) — Baseline, Prefix Cache OFF, `conc = 8`

| Engine | Config Basis | Prefill 512 (`tok/s` / `ms`) | Prefill 2048 (`tok/s` / `ms`) | Decode 1× (`tok/s`) | 2× / 4× / 8× Total (`tok/s`) | Peak RSS (`GiB`) | Greedy Match |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie`** | factory (`bf16` KV / `bf16` act) | **`1,084.3`** / **`973`** | **`1,048.1`** / **`3999`** | `48.05` | `73.22` / **`112.79`** / **`162.30`** | `15.99` | `100.0%` |
| `mlx-dspark` | factory (`bf16` KV, `--max-batch 8`) | `673.7` / `1566` | `724.0` / `5789` | **`57.97`** | **`73.59`** / `100.86` / `127.15` | **`15.46`** | `100.0%` |
| `llama.cpp` | factory (`f16` KV, `-np 8`) | `264.9` / `2779` | `253.5` / `11441` | `31.85` | `45.15` / `60.23` / `85.44` | `21.26` | `100.0%` |

#### 2. Inkling-2-Mini (4-bit) — Multi-Turn Prefix Similarity, Prefix Cache ON, `conc = 8`

| Engine | Config Basis | 0% Cold (`1×` / `8×`) | 20% Sim (`1×` / `8×`) | 50% Sim (`1×` / `8×`) | 80% Sim (`1×` / `8×`) | 80% 8× Wall | Peak RSS (`GiB`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie`** | factory (`bf16` KV / dual-pool RAM radix) | **`1,033.8`** / **`1,038.8`** | **`1,271.4`** / **`1,283.5`** | **`1,819.5`** / **`1,935.9`** | **`3,791.1`** / **`4,665.5`** | **`8.6 s`** | `15.78` |
| **`genie+dflash2`** | factory (`bf16` KV / dual-pool RAM radix) | `995.2` / `995.5` | `1,223.7` / `1,282.5` | `1,750.7` / `1,929.5` | `3,655.3` / `4,629.3` | `8.7 s` | `16.99` |
| `mlx-dspark` | factory (`bf16` KV, `--max-batch 8`) | `726.4` / `733.7` | `703.4` / `882.5` | `696.9` / `1,260.7` | `697.5` / `2,266.7` | `17.7 s` | **`15.50`** |
| `llama.cpp` | factory (`f16` KV, `-cram 8192`) | `243.1` / `231.0` | `244.9` / `232.6` | `244.9` / `234.3` | `245.0` / `235.5` | `112.8 s` | `30.97` |

#### 3. Inkling-2-Mini (4-bit) — Speculative Decoding (`+dflash2`), Prefix Cache OFF, `conc = 8`

| Engine | Config Basis | Prefill 512 (`tok/s` / `ms`) | Prefill 2048 (`tok/s` / `ms`) | Decode 1× (`tok/s`) | 2× / 4× / 8× Total (`tok/s`) | Peak RSS (`GiB`) | Greedy Match |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie+dflash2`** | factory (`bf16` KV / `bf16` act, `BF16` drafter) | **`1,083.6`** / **`974`** | **`1,046.2`** / **`4006`** | **`77.64`** (`1.62×`) | **`94.64`** / **`110.87`** / **`159.82`** | `16.46` | `100.0%` |
| `mlx-dspark+dflash2` | factory (`bf16` KV, 4-bit drafter) | `699.2` / `1509` | `730.4` / `5738` | `64.70` (`1.12×`) | `59.71` / `60.25` / `61.42` | **`15.69`** | `100.0%` |

#### 4. Inkling-2-Mini (4-bit) — Multimodal Vision (`1024×1024`, Cold Different Images & Multi-Turn Reuse)

| Engine | Config Basis | Cold `1×` TTFT | Cold `1×` Decode (`tok/s`) | Cold `2×` (`p50` / `agg` / `wall`) | Cold `4×` (`p50` / `agg` / `wall`) | Cold `8×` (`p50` / `agg` / `wall`) | Reuse `1×` T2 (`8×` Reuse `agg`) | Peak RSS (`GiB`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie`** | factory (`bf16` KV / dual-pool radix) | **`964 ms`** | `50.10` | **`1,651 ms`** / `36.5` / `3.5 s` | **`2,837 ms`** / **`41.9`** / **`6.1 s`** | **`5,351 ms`** / **`48.3`** / **`10.6 s`** | **`228 ms`** (**`151.5 tok/s`**) | **`16.19`** |
| **`genie+dflash2`** | factory (`bf16` KV / dual-pool radix) | `986 ms` | **`74.18`** | `2,054 ms` / **`39.0`** / **`3.3 s`** | `3,989 ms` / `41.1` / `6.2 s` | `7,123 ms` / `42.0` / `12.2 s` | `234 ms` (`144.3 tok/s`) | `16.98` |
| `llama.cpp` | factory (`mmproj-BF16`, `f16` KV) | `2,232 ms` | `30.73` |  |  |  | `632 ms` | `22.05` |

## Harness Unit Tests

```sh
make test harness
```
