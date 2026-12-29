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

## Benchmark Fairness & Anti-Inflation Checklist

Following the benchmark integrity principles documented in Ahmad Osman's [*How to Lie With Tokens/sec*](https://x.com/theahmadosman/status/2127291450861683018), `tools/bench/` enforces strict cross-engine guardrails so reported numbers cannot be inflated by warm caches, mismatched precision, CPU fallbacks, or thermal skew:

- **Cold salted prefill**: every cold prefill and TTFT prompt carries a unique per-repetition salt and runs with server prefix caching disabled (`--prefix-cache off`) so prefix caches never inflate cold TTFT or prefill `tok/s`.
- **Thermal cooldown (`--cooldown-s 30`)**: every run inserts a 30-second thermal stabilization pause between engines and suites so later arms are not penalized by heat from earlier runs.
- **Shared weights and drafters**: MLX-compatible engines (`genie`, `splash`, `oMLX`, `mlx-dspark`, `mlx-lm`) share identical target checkpoints and unquantized `BF16` DFlash2 drafters wherever supported; proprietary/native formats (`llama.cpp` GGUF, `uzu` Mirai, `strata` `.strt`) run their official checkpoints with explicit format labeling.
- **Explicit alignment labels**: bare names always denote each engine's out-of-the-box factory defaults; every non-default precision or runtime override is labeled explicitly as `(<engine> config)` and recorded in the per-run **Arm Alignment & Launch Parameters** table.
- **Native GPU execution for every engine**: every competitor launches with its optimal native Metal GPU configuration (`llama.cpp` with `-ngl 999 -fa auto`, `oMLX` built with `OMLX_WITH_CUSTOM_KERNEL=1`, `mlx-dspark` with `--max-batch N`, `uzu` with its bundled speculator).
- **Lossless parity verification**: greedy decode arms (`temperature = 0`) are checked against the `genie` baseline; lossy configurations (such as `strata M5 FAST` at `15.0%` greedy match) are explicitly flagged rather than mixed into lossless leaders.
- **Realistic stochastic AgentX sampling & `ignore_eos` semantic disclosure**: long-horizon coding-agent replay (`--agentx`, `semianalysis_cc_traces_weka_062126`, `c = 2`, `128K` context) sends identical per-request sampling fields (`temperature = 0.6`, `top_p = 0.95`, `top_k = 20`, `seed = 42`, plus AIPerf's `ignore_eos = true` and `--random-seed 42`) to every engine via `--extra-inputs`, aligns server concurrency (`--align-concurrency --concurrency 2`), and explicitly discloses `< 900s` local probes (`--unsafe-override`). Engines differ in how they interpret `ignore_eos = true`:
  - **`genie` (default / `--profile genie`), `omlx`, `mlx-lm`, `mlx-vlm`, and `mlx-dspark`** follow standard vLLM/SGLang semantics — suppressing stop-token termination while leaving EOS token logits unmasked.
  - **`splash` (`SamplingPolicy::excludesStopTokens`) and `llama.cpp` (`logit_bias = -INFINITY` on EOG)** mask all EOS/EOG token logits to `-inf` whenever `ignore_eos = true`. Under speculative decoding on long AgentX turns (`1,000–4,000` output tokens), masking EOS prevents post-EOS speculative divergence and yields materially higher accepted tokens per round.
  - **`kapitsa` (`v0.2.45`, `c3e5420f`)** parses `ignore_eos` in its HTTP handler (`src/api/chat_completions.cpp`), but its native Metal engine (`src/engine/engine.cpp`) leaves `ignore_eos` unimplemented (`src/engine/chat.h`: Splash backend only). Native `kapitsa` AgentX runs therefore terminate early on EOS (`finish_reason: "stop"`), flagged with `‡`.
  - **`inferrax` (`73e86594`)** hardcodes `ignore_eos: false` in its scheduler (`src/scheduler.rs:469`) and does not parse `ignore_eos` from HTTP requests. `inferrax` AgentX runs therefore terminate early on EOS (`4/15` = `26.7%` baseline / `5/15` = `33.3%` MTP, including `-86.6%` / `-87.8%` on the `4,044`-token Turn 17), flagged with `‡`.
  - To keep comparisons transparent and aligned, `genie` keeps EOS logit masking **off by default** and exposes opt-in `--mask-eos-on-ignore-eos` (enabled only in `tools/bench` `--profile splash` AgentX runs as `genie+dflash2 (splash config)` / `genie (splash config)`, applied coherently across target sampling, draft selection, and suffix lookup). All 8K/16K Standard Text suites (`prefill`, `decode`, `cached`, `concurrent`, `multiturn`, `vision`) send `"temperature": 0.0` (greedy argmax) with `ignore_eos = false`.

## Engine Factory Defaults & Alignment Matrix

Every benchmarked engine ships with different out-of-the-box precision, caching, batching, and acceleration defaults. The table below records the factory defaults verified from each engine's CLI and source code:

| Engine | Default Weights | Default KV Cache (`K/V`) & State | Default Activations | Vision (ViT) | Default Concurrency / CB | Default Prefix Cache | Speculative / DFlash2 Default | Neural Engine (ANE) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`genie`** | MLX `Q4G64`, Genie dynamic, or native `uzu` | `bf16` KV (`--kv-format`, optional `int8` / `hqk4v3` / `fp32`); `fp32` live GDN; cached GDN state follows `--kv-format` (`exact` for `bf16`/`fp32`, `int8` for `int8`/`hqk4v3`; override with `--cached-state-format`) | `bf16` (optional `int8` / `auto`) | Native (`BF16` weights) | `8` (`--concurrency 8` default, `>= 1`, continuous batching) | **On** (RAM 32-tok radix pages + scoped SSD cold tier `4g` default; `--no-prefix-cache-cold` disables SSD) | Auto-loads `<model>/speculator/` (`BF16` / `FP8`); `--no-speculative` disables | Apple9+ auto-calibrated on dense Q4G64 FFN (enabled when Roofline net gain `>= 5%` and UMA headroom holds; `--no-ane-accelerate` disables); Apple7/8 and sparse-MoE pure GPU |
| **`omlx`** | MLX `Q4G64` safetensors (`OMLX_WITH_CUSTOM_KERNEL=1`) | `bf16` KV default (optional `affine8`/`affine4`/`turboquant`); `fp32`/`bf16` GDN (`mlx-lm`) | `bf16` (optional `--omlx-a8-prefill`) | Native (`mlx-vlm` VLM engine) | `8` (`--max-concurrent-requests 8`, continuous batching) | **On** (RAM `8GB` hot cache + `8GB` paged SSD cache) | Toggleable (`dflash_enabled` `block = 8` on `Qwen3.8-27B`; external DFlash2 unsupported on `inkling2_loop`) | Off by default (optional `--omlx-ane-prefill`) |
| **`kapitsa`** | MLX safetensors (`nace-ai` unfolded layout on `Qwen4-35B-A3B`) | `fp16` KV (`NI_KV_I8=1` for `int8`); `fp32` live / `exact` cached | `bf16` (`--profile precise` default on Qwen4; `--profile fast` default on Inkling-2) | Native (`Qwen3.5` ViT) | `4` (`--slots auto`; non-batched `c = 2` MTP decode) | **On** (slot RAM + SSD `--disk-cache 8G`) | DFlash2 on supported models; built-in **MTP (depth 2)** on `Qwen4-35B-A3B` (`block_drafter_ok() == false`) | Auto on dense M1/M2/M4; GPU on sparse-MoE |
| **`uzu`** | Mirai 4-bit asym G64 + Block-32 RHT | `bf16` KV; `f32` GDN / conv state | `bf16` (RHT linear; `i8` for Trellis) | Unsupported | `1` (single `Mutex<ChatSession>`, serialized) | **On** (`--prefix-cache`, single-session prefix reuse) | Bundled `<model>/speculator/` (`4`-bit quantized DFlash2, `block = 16`, always on when bundled) | Unused (pure GPU) |
| **`splash`** | GGUF or MLX 4/5-bit safetensors | **`int8`** KV (`--kv-format int8`); running state `fp32`, cached state **`int8`** | **`auto`** (M5+ uses **INT8 / W4A8** on prefill chunks `> 64` rows and long-history attention queries) | Native MLX or `mmproj` (`BF16`) | `4` (`--max-concurrent-requests 4`, range `1..=8`, continuous batching) | **On** (RAM + SSD `--max-cache-disk auto`, up to 32 GiB) | Always-on DFlash2 (`BF16` drafter) + `--verify-rows auto` dynamic budget | **On** for dense long prefill (`--disable-ane` for GPU-only) |
| **`mlx-dspark`** | MLX `Q4G64` safetensors | `bf16` KV (`--kv-bits 0`; enabling 4/8-bit disables batching) | `bf16` | Unsupported | `1` (`--max-batch 1`; serialized unless raised) | **On** (2 LRU slots + 8192-tok recurrent rungs; SSD off) | `--mode auto` auto-enables DFlash2/DSpark and quantizes drafter to **`4`-bit** (`--drafter-bits 4`) | Unused (optional `--cpu-split`) |
| **`mlx-lm`** | MLX `Q4G64` safetensors | `bf16` KV (`--kv-bits None`; enabling KV quant disables batching) | `bf16` | Processor-gated (not enabled for `Qwen3.8-27B` MLX) | `32` decode / `8` prompt (continuous batching) | **On** (`--prompt-cache-size 10` LRU) | Unsupported on hybrid models (`ArraysCache` non-trimmable) | Unused (pure GPU) |
| **`llama.cpp`** | GGUF (`UD-Q4_K_M`, etc.) | `f16` KV (`-ctk f16 -ctv f16`); `f32` GDN | GGML Metal (`f16`/`bf16`, `-fa auto`) | `--mmproj` (`BF16`, GPU offload on) | `-1` (`auto`), continuous batching **on** | **On** (`--cache-prompt`, `-cram 8192` MiB, `-sps 0.10`) | Off by default (`-md <gguf> --spec-type draft-dflash2`, `--spec-draft-n-max` default `3`) | Unused (pure GPU) |
| **`dllm.cpp`** | GGUF (`Q4_0`, etc., `clover_moe` only) | `f16` KV; `f32` GDN | GGML Metal (`f16`/`bf16`, `-fa auto`) | Unsupported | `1` (`--spec-type self -np 1`) | **On** (`llama-server` cache; disabled via `-cram 0 -sps 0 --no-context-shift`) | Native self-speculative (`--spec-type self`, `width=16`, `entropy`, `e=6`, `coreset_top_p=0.9`, `penalties=on`) | Unused (pure GPU) |
| **`strata`** | Proprietary `.strt` (`SQv2-20` default; `M5 EXACT` / `M5 FAST` presets) | `fp16` KV default (`fp8` KV under `M5 FAST`) | `bf16` default (`int8` + `Q8/SF4` lossy under `M5 FAST`) | Native (`.strt` ViT) | Continuous batching **on** | No cross-request radix prefix cache | Off by default; bundled DFlash2 under `M5 FAST` (`15.0%` greedy match — lossy) | Unused (pure GPU) |
| **`inferrax`** | MLX (`native` / `mxfp4` / `Q8` / `BF16` trunk; GPU `Q8`/`BF16` trunk checkpoints vs `4bit-dynamic` `Q6` trunk) | `fp16` KV (`--kv-cache fp16\|fp32`); `fp32` live GDN state | `auto` | Unsupported | `8` (`--cc 8`, up to `64`, continuous batching) | **On** (`4` slots; `--prefix-cache-entries 0` disables) | Toggleable: native MoE-MTP (`--lookahead 3` on `nemochonk-nano-95b`) or `--draft <dir>` DFlash2 (`--lookahead 0` disables) | Unused (pure Metal GPU) |

### Comparison Labeling Convention

All result tables and benchmark charts follow a strict naming convention so configuration differences are explicit:

- **Bare engine name** (e.g., `genie`, `uzu`, `splash`, `mlx-dspark`, `mlx-lm`, `llama.cpp`, and their `+dflash2` variants): runs with that engine's own factory defaults (with suite-level context window, concurrency, and prefix-cache on/off controls documented per table).
- **`genie (<engine> config)` / `genie+dflash2 (<engine> config)`**: `genie` adjusted to match `<engine>`'s factory configuration and checkpoint — for example:
  - `genie (uzu config)`: `genie` natively loads `uzu` Block-32 Hadamard checkpoints (such as the exact `trymirai/Qwen3.8-27B-M` directory) with `--genie-kv-format bf16 --genie-activation-format bf16 --genie-no-ane-accelerate` (and matching speculative drafter when comparing `+dflash2`).
  - `genie+dflash2 (splash config)`: `genie` loading the same checkpoint + DFlash2 drafter as `splash` with `--genie-kv-format int8 --genie-activation-format int8` (plus `--genie-cached-state-format int8` on hybrid GDN models such as `Qwen3.8-27B` to match `splash`'s default `int8` cached states) and aligned concurrency / prefix-cache flags.
- **`genie+dflash2 (hqk4v3)` / `genie+dflash2 (hqk4v3, splash config)`**: `genie` running opt-in lossy folded-Hadamard `K4/V3` compressed global KV (`--genie-kv-format hqk4v3`, `4.41×`–`4.49×` smaller than `bf16`, `2.28×` smaller than `int8`) with either factory (`bf16` W4A16 activations, unmasked EOS) or `splash config` (`auto` W4A8 activations, `--mask-eos-on-ignore-eos`) settings — explicitly labeled rather than replacing bare factory `genie+dflash2`.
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
│   ├── omlx/                       # Cloned/pulled latest source + isolated venv + custom Metal kernels
│   ├── uzu/                        # Cloned/pulled latest source + cargo release build
│   ├── splash/                     # Cloned/pulled latest source + make build
│   ├── strata/                     # Cloned/pulled latest source + strata-inkling CMake build + venv
│   └── inferrax/                   # Cloned/pulled source (`erfanzar/inferrax`) + cargo release build (or `--engine-bin` / `INFERRAX_BIN`)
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
| `--model <key>` | `qwen3.8-27b` | Single catalog model (`qwen3.8-flash-next-coder-iq1m`, `qwen3.8-flash-next-iq3s`, `qwen3.8-flash-next-iq3xxs`, `qwen3.8-flash-next-iq2xs`, `nemochonk-nano-95b`, `deepseek-v4.1-flash-iq1m`, `deepseek-v4.1-flash-iq2xxs`, `muse-glimmer-1.5-30b`, `clover-35b-a3b`, `swift-qwen4-35b-a3b`, `cyber-frost-35b`, `qwen4-35b-a3b`, `hy4-flash`, `minicpm5-15b-a2.5b`, `qwen3.8-27b`, `inkling-2-mini`, `qwen3.5-9b`, `qwen3.5-27b`, `qwen3.6-35b-a3b`, `clef-flash`, `clef-2`, `cohere-transcribe-2.0-nano`, `cohere-transcribe-2.0`) |
| `--models <list>` | none (uses `--model`) | Comma-separated catalog models for multi-model runs (overrides `--model`) |
| `--engines <list>` | `genie,dllm.cpp,llama.cpp,mlx-lm,mlx-vlm,mlx-dspark,uzu,splash,strata,omlx,kapitsa,inferrax` | Comma-separated engines to benchmark |
| `--speculative-mode <mode>` | `both` | `off` (baseline where toggleable), `on` (`+dflash2` / `+mtp` / `+self-spec` arms only), or `both` |
| `--suites <list>` | `prefill,decode,cached,concurrent,multiturn` | Comma-separated workload suites (`prefill`, `decode`, `cached`, `concurrent`, `multiturn`, `vision`, `vision_concurrent`, `agentx`, `ppl`, generative & multimodal dataset eval suites `seceval`, `humaneval`, `livecodebench`, `mmmu-pro`, `math500`, `aime2024`, `gpqa-diamond`, `zebralogic`, SystemOne decision suites `workflow-evals`, `typed-decisions`, `safeagents-judge`, `systemone`, and ASR suites `asr-samples`, `open-asr`, `fleurs`, `asr-silence`, `asr-perf`) |
| `--agentx` | off | Opt-in InferenceX AgentX long-horizon coding replay (`semianalysis_cc_traces_weka_062126`; defaults `--context` to `131072`) |
| `--agentx-duration <secs>` | `900` | AgentX profiling duration in seconds (`< 900` adds `--unsafe-override` for quick local probes) |
| `--agentx-concurrency <n>` | `2` | AgentX concurrent trajectory lanes |
| `--agentx-temperature <f>` | none (`reproduce.sh`: `0.6`) | Sampling temperature forwarded via AgentX `--extra-inputs` (omitted unless passed) |
| `--agentx-top-p <f>` | none (`reproduce.sh`: `0.95`) | Nucleus sampling `top_p` forwarded via AgentX `--extra-inputs` (omitted unless passed) |
| `--agentx-top-k <n>` | none (`reproduce.sh`: `20`) | Top-k sampling bound forwarded via AgentX `--extra-inputs` (omitted unless passed) |
| `--agentx-seed <n>` | none (`reproduce.sh`: `42`) | Deterministic RNG seed forwarded via AgentX `--random-seed` and `--extra-inputs` (omitted unless passed) |
| `--prefix-cache <mode>` | `auto` | Server prefix-cache mode (`auto`, `on`, or `off`) |
| `--prefill-lengths <list>` | `512,2048` | Prompt token sizes for cold prefill |
| `--decode-tokens <n>` | `128` | Generated tokens per decode request |
| `--cached-prompt-tokens <n>` | `2048` | Prefix length for cached TTFT replay |
| `--vision-size <WxH>` | `1024x1024` | Synthetic image size for multimodal vision suites |
| `--vision-max-tokens <n>` | `64` | Max output tokens per vision request |
| `--concurrency <n>` | `4` | Single concurrency level for concurrent suite (overridden by `--concurrencies`) |
| `--concurrencies <list>` | none (uses `--concurrency`) | Comma-separated concurrency levels (e.g. `2,4,8`) |
| `--align-concurrency` | off | Align max concurrency across engines (`--concurrency`, `-np`, `--max-batch`, `--max-concurrent-requests`) |
| `--reps <n>` | `3` | Measured repetitions per workload (after 1 warmup) |
| `--cooldown-s <secs>` | `30` | Thermal stabilization pause (seconds) between engines and suites |
| `--context <n>` | `8192` | Context length passed to each server |
| `--force-drafter` | off | Set `GENIE_SPEC_FORCE=1` on Genie's `+dflash2` arm to bypass the 2 GiB memory gate |
| `--genie-kv-format <fmt>` | none (engine default `bf16`) | Forward `--kv-format <bf16\|int8\|hqk4v3\|fp32>` to `genie serve` |
| `--genie-activation-format <fmt>` | none (engine default `bf16`) | Forward `--activation-format <bf16\|int8\|auto\|fp32>` to `genie serve` |
| `--genie-cached-state-format <fmt>` | none (follows `--kv-format`: `exact` for `bf16`/`fp32`, `int8` for `int8`/`hqk4v3`) | Forward `--cached-state-format <exact\|int8>` to `genie serve` (dormant GDN snapshot format) |
| `--genie-no-ane-accelerate` | off | Forward `--no-ane-accelerate` to `genie serve` for explicit pure-GPU comparisons |
| `--genie-no-expert-streaming` | off | Forward `--no-expert-streaming` to `genie serve` for eager `FullResident` MoE loading (eliminates cold rep-1 lazy NVMe fault overhead when benchmarking GPU-resident roofline) |
| `--genie-mask-eos-on-ignore-eos` | off (auto-enabled on `--profile splash` AgentX) | Forward `--mask-eos-on-ignore-eos` to `genie serve` (masks EOS logits to `-inf` coherently across target sampling, draft selection, and suffix lookup when `ignore_eos = true`, matching Splash `excludesStopTokens`) |
| `--genie-prefix-cache-cold` | off | Enable Genie's scoped SSD cold prefix-cache tier inside an isolated per-run directory under `logs/` |
| `--genie-prefix-cache-disk-quota <size>` | `8g` | Cold-tier SSD quota forwarded to `genie serve` when `--genie-prefix-cache-cold` is set |
| `--genie-spec-method <method>` | `dflash2` | Speculative method for Genie's speculative arm: `dflash2` (default) or `mtp` (built-in native MoE-MTP auto-discovery without downloading external DFlash2) |
| `--inferrax-quant <quant>` | none (engine default `native`) | Optional `--quant` forwarded to `inferrax serve` (`native`, `nvfp4`, `mxfp4`, `int4-row`, `int8-row`, `mxfp8`, `nvfp8`, `int4`, `int8`, `fp16`, `bf16`) |
| `--inferrax-kv-cache <fmt>` | none (engine default `fp16`) | Optional `--kv-cache` forwarded to `inferrax serve` (`fp16` or `fp32`) |
| `--inferrax-expert-cache-mib <mib>` | none (SLRU auto) | Optional `--expert-cache-mib` SLRU routed-expert cache budget forwarded to `inferrax serve` |
| `--inferrax-lookahead <n>` | none (`3` on MTP `+`, `0` baseline) | Optional `--lookahead` depth (`0..15`) forwarded to `inferrax serve` |
| `--splash-aligned` | off | Pass aligned precision/verification flags (`--kv-format bf16 --activations bf16 --verify-rows all`, plus `--state-format fp32 --cached-states exact` on hybrid models) to `splash serve` |
| `--splash-disable-ane` | off | Pass `--disable-ane` to `splash serve` for GPU-only prefill comparisons (combine with `--splash-aligned` for `splash+dflash2 (genie config)`) |
| `--splash-ssd-cache-quota <size>` | `8G` | Persistent SSD cache quota forwarded to `splash serve` when prefix caching is enabled |
| `--mlx-dspark-kv-bits <bits>` | none (`0` / `bf16`) | Forward `--kv-bits <0\|4\|8>` to `mlx-dspark serve` |
| `--omlx-kv-format <fmt>` | `bf16` | oMLX KV precision (`bf16`, `affine8`, `affine4`, `turboquant`) |
| `--omlx-spec-method <method>` | `dflash2` | oMLX speculative decoding method (`dflash2` or `mtp`) |
| `--omlx-hot-cache-size <size>` | `8GB` | oMLX RAM hot prefix-cache quota |
| `--omlx-ssd-cache` | off | Enable oMLX paged SSD prefix-cache tier (`--omlx-ssd-cache-quota`, default `8GB`) |
| `--strata-preset <preset>` | `default` | Strata preset: `default` (`SQv2-20`), `m5-exact` (`STRATA_INK_M5MAX_EXACT=1`), or `m5-fast` (`STRATA_INK_M5MAX=1`, lossy) |
| `--no-update` | off | Skip `git pull` on existing engine checkouts |
| `--skip-build` | off | Reuse already compiled binaries without rebuilding |
| `--prepare-only` | off | Download models/drafters and build engines without running HTTP suites |
| `--clean-models` | off | Remove cached model entries under `$BENCH_HOME/models/` (scoped by `--model`/`--models` if given; unlinks symlinks without deleting targets) and exit |
| `--dry-run` | off | Print planned build, download, and server commands without executing them |
| `--model-dir <engine>=<path>` | none | Override cached target model path for an engine (repeatable; single-model runs; preserves Hugging Face Hub snapshot `.gguf` symlink filenames by canonicalizing only the parent directory so `.gguf` extensions and split-shard discovery never break) |
| `--draft-dir <engine>=<path>` | none | Override cached DFlash2 drafter path for an engine (repeatable; single-model runs) |
| `--engine-bin <engine>=<path>` | none | Use an existing executable for an engine (repeatable) |
| `--pin <engine>=<ref>` | none | Pin an engine repository to a specific commit or tag (repeatable) |
| `--eval-duration <secs>` | `0` (full dataset) | Wall-clock budget per dataset eval suite (`seceval`, `humaneval`, `math500`, `aime2024`) |
| `--eval-drain-timeout <secs>` | `120` | Seconds to drain in-flight eval requests after `--eval-duration` expires before cancelling stragglers |
| `--eval-max-items <n>` | none | Optional cap on deterministically shuffled items per dataset eval suite |
| `--eval-concurrency <n>` | `4` | Concurrent in-flight requests during dataset eval suites |
| `--eval-reasoning-effort <lvl>` | none | Reasoning effort (`off`/`none`/`low`/`medium`/`high`/`xhigh`/`max`; `high`/`xhigh`/`max` auto-raise context and `max_tokens` to `32768`) |
| `--eval-temperature <f>` / `--eval-top-p` / `--eval-top-k` | `0.0` / none / none | Sampling controls for dataset eval suites |
| `--eval-seed <n>` | `42` | Deterministic seed for dataset shuffling and sampling |
| `--eval-max-tokens <n>` | auto (`32768` under `high`/`xhigh`) | Max output tokens per eval request |
| `--max-images <n>` | none | Optional `--max-images` forwarded to `genie serve` (e.g., `32`) and used as upper bound for SystemOne multi-image performance buckets |
| `--systemone-image-counts <list>` | auto (`(16, --max-images)` when `--max-images > 16`) | Comma-separated positive image counts for SystemOne multi-image throughput checks (e.g., `16,32`) |
| `--systemone-image-size <WxH>` | `256x256` | Synthetic PNG dimensions (`width >= 32`, `height >= 32`) for SystemOne multi-image throughput checks |
| `--eval-dataset-dir <dir>` | none (`None`) | Optional local directory of dataset files for offline runs (automatically caches verified datasets under `$BENCH_HOME/datasets/<suite>/`) |
| `--mlx-variant <variant>` | none (`4bit-dynamic` for Clover) | Optional MLX dynamic checkpoint variant (`4bit-dynamic`, `5bit-dynamic`, `8bit-dynamic`, `oq4e-mtp` for models with dynamic variants such as `nemochonk-nano-95b`, `swift-qwen4-35b-a3b`, `muse-glimmer-1.5-30b`, `clover-35b-a3b`, `clef-2`, and `cohere-transcribe-2.0*`) |
| `--clover-acceptance <mode>` | none (engine default `entropy`) | Clover self-speculative acceptance policy override (`entropy` or `exact`; forwards `GENIE_CLOVER_ACCEPTANCE`) |
| `--clover-verify-experts <n>` | none (`8` on Genie, `6` on `dllm.cpp`) | Clover self-speculative verifier routed experts count (`6` or `8`; forwards `GENIE_CLOVER_VERIFY_EXPERTS`) |
| `--clover-penalties <on\|off>` | none (`on` for self-spec, `off` for AR) | Clover response-only penalty mode (`on` or `off`; forwards `GENIE_CLOVER_PENALTIES`) |

## Measured Metrics

- **Cold Prefill** (`prefill`): median prefill throughput (`tok/s`) and TTFT (`ms`) across unique salted prompts so prefix caches do not skew cold prefill.
- **Steady-State Decode & DFlash2 Speedup** (`decode`): median post-TTFT decode throughput (`(tokens - 1) / (eof - ttft)`) at `temperature = 0`, plus automatic `DFlash2 Speedup` (`decode_dflash2 / decode_baseline`, formatted as `N.NN× (+P.P%)`) and TTFT delta (`ms`) for toggleable engines.
- **Cached TTFT** (`cached`): replay TTFT (`ms`) on a repeated prompt prefix with prefix caching enabled.
- **Concurrent Aggregate Decode** (`concurrent`): aggregate output `tok/s` across `N` simultaneous streaming clients.
- **Generic Accuracy & Anti-Collapse Eval Suites** (`seceval`, `humaneval`, `livecodebench`, `mmmu-pro`, `math500`, `aime2024`, `gpqa-diamond`, `zebralogic`): commit-pinned, SHA-256-verified datasets (`XuanwuAI/SecEval`, `openai/human-eval` and `livecodebench/code_generation_lite` `0fe84c39` in a macOS `sandbox-exec` + `ulimit` subprocess, `MMMU/MMMU_Pro` `0d7426df` multimodal `image_url`, `HuggingFaceH4/MATH-500`, `QwenLM/Qwen2.5-Math` AIME24, `fingertap/GPQA-Diamond` `68be7564` SHA-256 `fdd6e951...`, `WildEval/ZebraLogic` `grid_mode` `0a473f5a` SHA-256 `545cd5cc...` — see [tools/bench/README.md](../tools/bench/README.md) for exact commit SHAs) reporting accuracy, per-item and mean/median completion & reasoning token counts (`eval_<suite>_{mean,median}_{completion_tokens,reasoning_tokens}`) and wall-clock latency (`eval_<suite>_{mean,median}_latency_s`), `eval_<suite>_repetition_collapse_count`, `eval_<suite>_truncated_thinking_count`, `eval_<suite>_cjk_drift`, `eval_<suite>_empty_answer`, `<atem:...>` tool-call checks, per-model paired `item_id` intersection `Delta pp`, and cross-model paired comparisons (`eval_cross_model_paired_comparisons`: paired `Delta pp`, mean/median token reduction `%`, and latency speedup `×` across models such as `swift-qwen4-35b-a3b` vs `qwen4-35b-a3b`). Pair with `genie eval-ppl` for teacher-forced perplexity comparisons across quantization presets.
- **Decision / SystemOne Calibration & Performance Suites** (`workflow-evals`, `typed-decisions`, `safeagents-judge`, `systemone` on `--model clef-flash` or `--model clef-2`): exercises `POST /v1/systemone` (auto-skipping speculative drafters and generative-only suites; isolating per-run `GENIE_REGISTRY` and `GENIE_CONTROL_SOCKET` env vars inside `benchmark_engine`), decodes commit-pinned SHA-256-verified Hugging Face Parquet datasets — including all 4 `typesafeAI/evalsafe-*` workflows (`invoice-processing`, `customer-service`, `security-incidents`, `agent-trace-observability`), `LocalLLaMA/typed-decisions` `56e5fa72`, and `harness-hub/safeagents-judge-bench` `c71a3e14` — with a zero-third-party-dependency Snappy/ZSTD (`CODEC_ZSTD = 6`)/Thrift/Dremel reader (`parquet_stdlib.py`), and reports Accuracy (micro & macro), KL from gold, Brier, 10-bin ECE, Balanced Accuracy, AUROC, False Block Rate, Category Macro F1, `NaN/Inf` counts, probability-sum deviation, cold/fan-out (`1`/`16`/`64`)/prefix-reuse latency, long-context (`8k`/`16k`/`32k`) cold vs warm scaling, multi-image throughput (`--max-images`, `--systemone-image-counts`, `--systemone-image-size`), concurrent QPS (`1×`/`4×`/`8×`), Peak RSS, and paired calibration deltas across arms.
- **ASR Accuracy, Alignment & Performance Suites** (`asr-samples`, `open-asr`, `fleurs`, `asr-silence`, `asr-perf` on `--model cohere-transcribe-2.0-nano` or `--model cohere-transcribe-2.0`): exercises `POST /v1/audio/transcriptions` and `POST /v1/audio/alignments` using seek-based row-group Parquet streaming (stratified across duration-sorted shards without full-file OOM or shard-0 bias) across pinned datasets (`tests/samples.json` 28 clips / 14 languages per model, [`hf-audio/esb-datasets-test-only-sorted`](https://huggingface.co/datasets/hf-audio/esb-datasets-test-only-sorted) @ `de79e57adf9983993bcc72586d7313460825f5eb`, and [`google/fleurs`](https://huggingface.co/datasets/google/fleurs) @ `70bb2e84b976b7e960aa89f1c648e09c59f894dd` with the 14-language locale-to-ISO map `cmn_hans_cn <-> zh`, `ar_eg <-> ar`, `es_419 <-> es`, `pt_br <-> pt`, `de_de <-> de`, `el_gr <-> el`, `en_us <-> en`, `fr_fr <-> fr`, `it_it <-> it`, `ja_jp <-> ja`, `ko_kr <-> ko`, `nl_nl <-> nl`, `pl_pl <-> pl`, `vi_vn <-> vi`), enforces paired anti-collapse tolerances vs native `BF16` (`8bit-dynamic`: `<= +0.15 pp` WER/CER, `<= 0.50 pp` `F1@20ms` drop; `5bit-dynamic`: `<= +0.35 pp`, `<= 1.00 pp`; `4bit-dynamic`: `<= +0.75 pp`, `<= 1.50 pp`; silence hallucination `<= 1.0%` across all presets), and measures short-form (`5 s`), long-form (`65 s`), timestamped (`10ms`/`80ms`), forced-alignment, and concurrent (`c = 1, 4, 8`) `RTFx`, latency `p50`, and Peak RSS.
- **Guardrails**: peak resident memory (`Peak RSS GiB`) and greedy prefix agreement against the same model's `genie` baseline.

## Benchmark Results

Results below were collected over local loopback OpenAI-compatible HTTP endpoints (`ctx = 8192`, `temperature = 0`, 1 warmup + 3 measured repetitions, `--cooldown-s 30` thermal stabilization between arms, median reported) across **latest upstream engine builds** aligned on both **Apple M5 Max** and **Apple M2 Ultra**.

### Checkpoint Selection

To keep cross-engine comparisons fair, `tools/bench/` shares identical upstream MLX checkpoints and DFlash2 drafters wherever engines support the same format, and uses each engine's official native format otherwise:

| Model | Shared MLX 4-bit (`genie`, `splash`, `omlx`, `mlx-lm`, `mlx-dspark`) | Shared DFlash2 Drafter | Native Alternative Formats |
| --- | --- | --- | --- |
| **Qwen3.8-Flash-Next** | — *(GGUF-only `qwen4exp`)* | — | Primary 256E `Coder IQ1_M`: [`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF) (`qwen3.8-flash-next-coder-iq1m`, 2-shard `IQ1_M` + split NVMe `IQ4_NL` PLE + root `mmproj-Qwen3.8-Flash-Next-BF16.gguf`); unpruned 512E siblings: [`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) (`qwen3.8-flash-next-iq3s`, `qwen3.8-flash-next-iq3xxs`, `qwen3.8-flash-next-iq2xs`), shared by `genie` and `llama.cpp` (`-lm mmap --lazy-mode on --jinja`) |
| **NemoChonk-Nano-95B-A7B-Preview** | [`gpustack/NemoChonk-Nano-95B-A7B-Preview-MLX-4bit-dynamic`](https://huggingface.co/gpustack/NemoChonk-Nano-95B-A7B-Preview-MLX-4bit-dynamic) (`5bit-dynamic` / `8bit-dynamic` / [`oQ4e-mtp`](https://huggingface.co/mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp) via `--mlx-variant`, and [`oQ3e-mtp`](https://huggingface.co/mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ3e-mtp) shared by `genie` & `inferrax` on 64 GiB hosts) | [`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2) (`BF16`) or native 3-token MoE-MTP | `inferrax` runs GPU `Q8`/`BF16` trunk checkpoints (`oQ3e-mtp` / `oQ4e-mtp` / `5bit-dynamic` / `8bit-dynamic`), whereas `genie` supports all presets including `4bit-dynamic` (`Q6G64` trunk + `Q8G64` boundary + lossless `MXFP4` experts) |
| **DeepSeek-V4.1-Flash-1214** | — *(GGUF-only `deepseek41`)* | — | [`ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) (`IQ1_M/*.gguf` primary 5 shards or `IQ2_XXS/*.gguf` secondary 5 shards + root `DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf`, shared by `genie` `--ple` and `llama.cpp` `--ple --lazy-mode auto`) |
| **Muse-Glimmer-1.5-30B** | [`gpustack/Muse-Glimmer-1.5-30B-MLX-4bit-dynamic`](https://huggingface.co/gpustack/Muse-Glimmer-1.5-30B-MLX-4bit-dynamic) (`5bit-dynamic` / `8bit-dynamic` via `--mlx-variant`, bundled `speculator/`) | [`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant) (`BF16`) | `splash` factory reference: `meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K` (`+mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`) |
| **Clover-35B-A3B-Preview** | [`gpustack/Clover-35B-A3B-Preview-MLX-4bit-dynamic`](https://huggingface.co/gpustack/Clover-35B-A3B-Preview-MLX-4bit-dynamic) (`5bit-dynamic` / `8bit-dynamic` via `--mlx-variant`) | — *(native self-speculative)* | `dllm.cpp`: [`Diffuspace/Clover-35B-A3B-Preview-GGUF`](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview-GGUF) (`Clover-35B-A3B-Preview-Q4_0.gguf`) |
| **Qwen4-35B-A3B** | [`mlx-community/Qwen4-35B-A3B-4bit`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit) (`Q4G64`, and dynamic [`gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic`](https://huggingface.co/gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic) with bundled `speculator/`) | [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (`BF16`) | `llama.cpp`: [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (`UD-Q4_K_M`, 2-shard, `32.8 GiB`) |
| **MiniCPM5-15B-A2.5B** | [`openbmb/MiniCPM5-15B-A2.5B-MLX`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-MLX) (`Q4G128`, expanded losslessly to `G64` at load) | — | `llama.cpp`: `MiniCPM5-15B-A2.5B-Q4_K_M.gguf` (`8.5 GiB`) |
| **Inkling-2-Mini** | [`mlx-community/Inkling-2-Mini-4bit`](https://huggingface.co/mlx-community/Inkling-2-Mini-4bit) (and dynamic [`gpustack/Inkling-2-Mini-MLX-4bit-dynamic`](https://huggingface.co/gpustack/Inkling-2-Mini-MLX-4bit-dynamic) with bundled `FP8` drafter) | [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) (`BF16`) | `llama.cpp`: [`unsloth/Inkling-2-Mini-GGUF`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) (`UD-Q4_K_M` + `mmproj-BF16.gguf`)<br>`strata`: [`strata-engine/Inkling-2-Mini-Strata`](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) (`Inkling-2-Mini-SQ-20.strata` + `Inkling-2-Mini-Vision.strata`) |
| **Qwen3.8-27B** | [`mlx-community/Qwen3.8-27B-4bit`](https://huggingface.co/mlx-community/Qwen3.8-27B-4bit) | [`incoai/Qwen3.8-27B-DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) (`BF16`) | `llama.cpp`: [`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) (`UD-Q4_K_M` + `mmproj-BF16.gguf`) + [`z-lab/Qwen3.8-27B-DFlash2-GGUF`](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2-GGUF) (`Q8_0`)<br>`uzu` (and `genie (uzu config)`): [`trymirai/Qwen3.8-27B-M`](https://huggingface.co/trymirai/Qwen3.8-27B-M) |

**Choosing between uniform `Q4G64` and dynamic mixed-precision checkpoints**:

- **Uniform `Q4G64` MLX checkpoints** (e.g., [`mlx-community/Qwen3.8-27B-4bit`](https://huggingface.co/mlx-community/Qwen3.8-27B-4bit) paired with [`incoai/Qwen3.8-27B-DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2)) are used in the cross-engine tables below for 1:1 weight parity across MLX-compatible engines and automatically unlock Apple9+ ANE prefill acceleration on dense `qwen3_5` models.
- **Genie dynamic mixed-precision checkpoints** in the [`gpustack/genie`](https://huggingface.co/collections/gpustack/genie) Hugging Face collection (such as [`gpustack/Qwen3.8-27B-Coder390-MLX-4bit-dynamic`](https://huggingface.co/gpustack/Qwen3.8-27B-Coder390-MLX-4bit-dynamic), [`gpustack/Qwen3.8-27B-Coder390-MLX-5bit-dynamic`](https://huggingface.co/gpustack/Qwen3.8-27B-Coder390-MLX-5bit-dynamic), and [`gpustack/Inkling-2-Mini-MLX-4bit-dynamic`](https://huggingface.co/gpustack/Inkling-2-Mini-MLX-4bit-dynamic)) are converted with [`tools/convert/`](../tools/convert/) to preserve higher bit-width on sensitive projections and ship with bundled `speculator/` weights. They run pure GPU on dense models and are intended for coding-agent or production workloads that prioritize higher output precision over ANE prefill.

### Tested Engine Versions & Reproducibility

| Engine | Version / Commit | Weights (`Qwen3.8-27B` 4-bit) | KV / State Precision | DFlash2 Drafter (`block = 8`) | Unsupported / Skipped Workloads (Exact Reasons) |
| --- | --- | --- | --- | --- | --- |
| **`genie`** | `v0.3.1` (`ba9f3e92` for `Qwen4-35B-A3B` AgentX; `v0.2.1` for earlier suites) | MLX `Q4G64` (`15.0 GiB` VLM) | `BF16` KV / `FP32` GDN (`BF16` default; `INT8` KV & W4A8 optional) | Shared `DFlash2-BF16` (plus optional `FP8 e4m3` on `Inkling-2-Mini` and bundled `uzu` Weaver) | Covers all text, prefix-cache, speculative, AgentX, and vision scenarios for `Qwen3.8-27B` and `Inkling-2-Mini` |
| `omlx` | `46ffb230cb28` (`0.8.5` @ `8b153658` for `Qwen4-35B-A3B`; `OMLX_WITH_CUSTOM_KERNEL=1`) | MLX `Q4G64` (`15.0 GiB` VLM) | `BF16` KV / `FP32`/`BF16` GDN (`mlx-lm`) | Shared `DFlash2-BF16` (`block = 8`) on `Qwen3.8-27B` | External DFlash2 unsupported on `inkling2_loop` (requires bundled `mtp.safetensors`); baseline (`dflash_enabled: false`) on `Qwen4-35B-A3B` |
| `llama.cpp` | `94be107ac2f2` (`230c2d5d6` for `Qwen4-35B-A3B`) | `UD-Q4_K_M` GGUF (`+mmproj-BF16`, `-fa auto`) | `FP16` KV / `FP32` GDN | `Q8_0` GGUF (`--spec-draft-n-max 7`) | No DFlash2 for `inkling2_loop` or `Qwen4-35B-A3B`; cannot rewind GDN state on mid-turn branches |
| `mlx-lm` | `3c5fda5c25b7` | MLX `Q4G64` (`15.0 GiB` VLM) | `BF16` KV / `BF16` GDN | Unsupported | No DFlash2 (hybrid `ArraysCache` non-trimmable); no `image_url` VLM; no `inkling2_loop` |
| `mlx-dspark` | `70dd0763b7e6` | MLX `Q4G64` (`15.0 GiB` VLM) | `BF16` KV / `BF16` GDN | Shared `DFlash2-BF16` (4-bit quantized by default, `--max-draft 7`) | No `image_url` VLM; `--mode dflash` serializes `Qwen3.8-27B` decode even with `--max-batch 8`; no `Qwen4-35B-A3B` |
| `uzu` | `eaf044ebd8bb` | Mirai 4-bit `fwht32` (`13.5 GiB`, text-only) | `BF16` KV / `FP32` GDN | Bundled 4-bit Hadamard + Weaver (`16`-node M5 / `8`-node M2U) | Omitted from `conc = 8` (single `Mutex<ChatSession>` serializes HTTP); no `image_url` VLM; no `inkling2_loop` |
| `splash` | `63603d4664ba` (`v1.7.7` @ `26e237f` for `Qwen4-35B-A3B` AgentX; `v1.7.6` @ `847c53d8` for Standard Text) | MLX `Q4G64` (shared with `genie` on `Qwen4-35B-A3B`, `Qwen3.8-27B`, and `Inkling-2-Mini`) | Default `INT8` KV / `INT8` cached (`BF16` KV / `exact` cached / `BF16` act under `splash+dflash2 (genie config)`) | Shared `DFlash2-BF16` (always-on, `--verify-rows auto`) | Always-on DFlash2 (no baseline arm); benchmarked on Apple M5 Max (`apple10` / Metal 4) |
| `strata` | `8db8753d5585` | Proprietary `.strt` (`Inkling-2-Mini` only: `SQv2-20` / `M5 EXACT` / `M5 FAST`) | `FP16` KV default (`FP8` KV under `M5 FAST`) | Bundled DFlash2 under `M5 FAST` (`INT8 + FP8 KV + Q8/SF4`, lossy `15.0%` greedy match) | `Inkling-2-Mini` only (proprietary `.strt` format); no `Qwen3.8-27B`; no cross-request radix prefix cache |
| `inferrax` | `73e86594` (for `NemoChonk-Nano-95B-A7B-Preview`) | MLX `oQ3e-mtp` (`46.6 GiB`, `Q3G64` experts + `Q8` trunk + `MXFP4` MTP) | `FP16` KV / `FP32` GDP | Native MoE-MTP (`--lookahead 3`; `--lookahead 0` baseline) | Benchmarked on `NemoChonk-Nano-95B-A7B-Preview` (`64 GiB` M5 Max); no `Q6` trunk (`4bit-dynamic`) or `image_url` VLM |

#### Reproduce All Suites (Prepare Models, Build Engines & Run)

The committed script [`tools/bench/reproduce.sh`](../tools/bench/reproduce.sh) builds `genie`, downloads and caches all target checkpoints and DFlash2 drafters into `$BENCH_HOME/models/`, clones and builds all rival engines into `$BENCH_HOME/engines/` (pinned to the tested commits above), and reproduces every factory, config-aligned (`uzu` PK including Multi-Turn & bundled Weaver, `splash`, `strata`, `omlx`), and opt-in AgentX (`RUN_AGENTX=1`) benchmark row reported in the tables and SVG charts below. Set `RUN_SPLASH=0 RUN_STRATA=0` on non-Metal-4 hosts (Apple7/8/9, such as M2 Ultra):

```bash
# Apple M5 Max / Metal 4 full suite (Text, Multi-Turn, Vision)
./tools/bench/reproduce.sh

# Apple M2 Ultra (Apple8, non-Metal-4)
RUN_SPLASH=0 RUN_STRATA=0 ./tools/bench/reproduce.sh

# Include 4-engine speculative AgentX coding replay (300s probe, c=2, 128K, T=0.6)
RUN_AGENTX=1 ./tools/bench/reproduce.sh
```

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

# Qwen3.8-Flash-Next (Coder IQ1_M primary, or unpruned 512E iq3s/iq3xxs/iq2xs + split NVMe IQ4_NL PLE + root mmproj) AgentX vs llama.cpp on Apple M2 Ultra
python3 tools/bench/run.py --model qwen3.8-flash-next-coder-iq1m --engines genie,llama.cpp \
  --speculative-mode off --agentx --agentx-duration 900 --agentx-concurrency 2 \
  --align-concurrency --skip-build --no-update

# DeepSeek-V4.1-Flash-1214 (IQ1_M primary / IQ2_XXS secondary + NVMe Engram-IQ4_NL.gguf) AgentX vs llama.cpp on Apple M2 Ultra (60-core apple8, 192 GiB UMA)
python3 tools/bench/run.py --model deepseek-v4.1-flash-iq1m --engines genie,llama.cpp \
  --speculative-mode off --agentx --agentx-duration 900 --agentx-concurrency 2 \
  --align-concurrency --skip-build --no-update
```

For GGUF-only models (`mlx_repo == ""`, such as `qwen3.8-flash-next-{coder-iq1m,iq3s,iq3xxs,iq2xs}` and `deepseek-v4.1-flash-{iq1m,iq2xxs}`), `tools/bench/` downloads or links all split backbone shards plus shared root PLE/Engram and `mmproj` files (preserving HF Hub snapshot `.gguf` symlink filenames when `--model-dir` overrides are used). For `qwen3.8-flash-next-*`, `tools/bench/` launches `genie serve --model <shard-1.gguf>` (auto-discovering split Shard 2 PLE and root `mmproj-Qwen3.8-Flash-Next-BF16.gguf`) against `llama-server -m <shard-1.gguf> -lm mmap --lazy-mode on --jinja`. For `deepseek-v4.1-flash-*`, it passes `--model <shard-1.gguf> --ple <engram.gguf>` to `genie serve` and `-m <shard-1.gguf> --ple <engram.gguf> --lazy-mode auto` to `llama-server`.

---

### Don't Lie with tok/s — AgentX Long-Horizon Coding Replay

![Don't Lie with tok/s — AgentX Long-Horizon Coding Replay](./assets/diagrams/bench-agentx.svg)

Raw single-request decode `tok/s` can look impressive while hiding concurrency serialization, prefix-cache evictions, or minute-long TTFT stalls. Measured on Apple M5 Max (`64 GiB` UMA) with `agentx-harness` replaying `semianalysis_cc_traces_weka_062126` (`--agentx-concurrency 2 --context 131072`, `--align-concurrency --concurrency 2`, `--prefix-cache on`, stochastic coding sampling `temperature = 0.6`, `top_p = 0.95`, `top_k = 20`, `seed = 42`), ordered newest model first. `Qwen4-35B-A3B` and `MiniCPM5-15B-A2.5B` run the full `900s` steady-state submission floor; `NemoChonk-Nano-95B-A7B-Preview`, `Muse-Glimmer-1.5-30B`, `Inkling-2-Mini`, and `Qwen3.8-27B` are `300s` speculative probes (`--unsafe-override`).

#### NemoChonk-Nano-95B-A7B-Preview (95.2B / 6.7B Latent MoE) — Speculative AgentX (`300s / c = 2 / 128K / T = 0.6`)

Sorted descending by `Per-User (tok/s)` (head-to-head `genie` vs `inferrax` `73e86594` on the exact shared `mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ3e-mtp` checkpoint with NVMe-streamed MoE experts and native 3-token MoE-MTP, alongside `genie` on lossless `gpustack/NemoChonk-Nano-95B-A7B-Preview-MLX-4bit-dynamic`):

| Engine | Config Basis | Per-User (tok/s) | Output (tok/s) | TTFT p50 / p90 (ms) | ITL p50 / p90 (ms) | Cache Hit | Requests (Err) | Peak RSS (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie+mtp`** | factory (`oQ3e-mtp`, `bf16` KV / `bf16` act / exact GDP+KV radix / native 3-tok MTP) | **`47.13`** | `8.93` | **`4,184.0`** / **`8,762.8`** | **`21.23`** / **`24.23`** | `97.9%` | `8 (0)` | `30.55` |
| **`genie (4bit-dynamic)`** | factory (`4bit-dynamic` `MXFP4` + `Q6/Q8`, `bf16` KV / `bf16` act, baseline) | `46.79` | `5.33` | `10,582.7` / `18,762.3` | `21.38` / `66.61` | **`98.4%`** | `6 (0)` | **`23.38`** |
| **`genie+mtp (4bit-dynamic)`** | factory (`4bit-dynamic` `MXFP4` + `Q6/Q8`, `bf16` KV / `bf16` act / native 3-tok MTP) | `46.25` | `9.69` | `4,765.9` / `11,104.0` | `21.62` / `27.41` | `97.7%` | `9 (0)` | `32.33` |
| **`genie`** | factory (`oQ3e-mtp`, `bf16` KV / `bf16` act / exact GDP+KV radix, baseline) | `44.12` | `11.58` | `4,968.3` / `175,139.9` | `22.67` / `31.56` | `87.7%` | `10 (0)` | `35.63` |
| `inferrax` ‡ | custom (`oQ3e-mtp`, `fp16` KV / `mxfp4` / SLRU `20480 MiB` / `--lookahead 0`) | `42.49` | `17.26`‡ | `5,601.4` / `21,030.7` | `23.54` / `51.13` | `92.4%` | `15 (0)`‡ | `25.06` |
| `inferrax+mtp` ‡ | custom (`oQ3e-mtp`, `fp16` KV / `mxfp4` / SLRU `20480 MiB` / `--lookahead 3`) | `41.19` | `16.87`‡ | `5,627.8` / `21,173.8` | `24.28` / `42.91` | `92.4%` | `15 (0)`‡ | `26.28` |

> **‡ `inferrax` (`73e86594`) `ignore_eos` disclosure**: `inferrax` hardcodes `ignore_eos: false` in `src/scheduler.rs:469` and ignores AIPerf's `ignore_eos = true`, terminating early on EOS on `4/15` (`26.7%`, `-9.7%` avg OSL mismatch) baseline turns and `5/15` (`33.3%`, `-11.2%` avg) MTP turns — including Turn 17 (`isl = 97,049`), which requested `4,044` output tokens but stopped at `541` (`-86.6%`) / `495` (`-87.8%`), skipping `~3,500` decode tokens (`~85 s`) and inflating `Completed` and `Output tok/s`. All `genie` rows honor `ignore_eos = true` with `0.0%` OSL mismatch.

#### Muse-Glimmer-1.5-30B (4-bit Dense) — Speculative AgentX (`300s / c = 2 / 128K / T = 0.6`)

Sorted descending by `Per-User (tok/s)` (4 sequential `genie` arms on `main @ 2ca74c2c` alongside `splash` `1.9.0`, `f3e5792c`, on the exact same `gpustack/Muse-Glimmer-1.5-30B-MLX-4bit-dynamic` checkpoint and bundled `BF16` DFlash2 drafter `meta-models/Muse-Glimmer-1.5-30B-assistant`, `--cooldown-s 30`, isolated RAM + `8 GiB` SSD prefix cache):

| Engine | Config Basis | Per-User (tok/s) | Output (tok/s) | TTFT p50 / p90 (ms) | ITL p50 / p90 (ms) | Cache Hit | Requests (Err) | Peak RSS (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie+dflash2`** | factory (`bf16` KV / `bf16` W4A16 act / SSD `8g`, unmasked EOS) | **`74.85`** | `28.18` | `5,510` / `31,236` | **`13.4`** / `33.2` | `92.5%` | `15 (0)` | `9.97` |
| **`genie+dflash2 (hqk4v3, splash config)`** | `hqk4v3` KV / `auto` W4A8 act / `--mask-eos-on-ignore-eos` / SSD `8g` | `70.47` (`2.60×`) | `27.86` | **`4,223`** / `25,934` | `14.2` / `31.3` | `92.5%` | `15 (0)` | `12.36` |
| **`genie+dflash2 (hqk4v3)`** \* | `hqk4v3` KV / `bf16` W4A16 act / SSD `8g`, unmasked EOS | `67.77` | `25.65` | `4,656` / `14,784`\* | `14.8` / `32.6` | `96.6%`\* | `14 (0)` | `16.04` |
| **`genie+dflash2 (splash config)`** | `int8` KV / `auto` W4A8 act / `--mask-eos-on-ignore-eos` / SSD `8g` | `65.24` (`2.41×`) | **`34.54`** (`2.21×`) | `4,488` / `23,747` | `15.3` / **`30.0`** | **`93.0%`** | **`16 (0)`** | `13.99` |
| `splash+dflash2 (genie config)` | `bf16` KV / `bf16` act / `verify-rows all` / ANE auto / SSD `8G` | `33.06` | `27.97` | `5,399` / `24,773` | `30.3` / `56.3` | `92.4%` | `15 (0)` | `9.85` |
| `splash+dflash2` | factory (`int8` KV / `auto` W4A8 act / ANE auto / SSD `8G`) | `27.10` | `15.60` | `4,225` / **`10,068`** | `32.8` / `51.5` | `92.8%` | `14 (0)` | **`8.07`** |

> **`HqK4V3` disclosure, physical UMA footprint, and `300s` turn-boundary pairing**:
> - **Lossy `HqK4V3` KV & verified quality**: `hqk4v3` is opt-in lossy folded-Hadamard `K4/V3` global KV (`4.41×` compression at `head_dim = 128`, `116 B/token/head` vs `512 B` for `bf16`; `2.28×` vs `int8`). On `Muse-Glimmer-1.5-30B-MLX-4bit-dynamic`, long-context `genie eval-ppl` (`4K`–`32K`) shifts by only `+0.36%`–`+0.41%` vs `bf16` KV with zero drift across `8×` context expansion, `16K` 4-depth needle-in-a-haystack (`10% / 35% / 65% / 90%`, DFlash2 active) scores `4/4` (`100%`) exact recall, and strict JSON tool-call sanity shows `unique_4gram_ratio = 1.0` (`0` repetition collapse).
> - **Physical UMA (`peak_phys_footprint`)**: Across all 4 sequential Genie arms (`0` request errors, `0` context overflows, `0` OSL mismatches), `genie+dflash2 (hqk4v3, splash config)` achieves the lowest runtime `peak_phys_footprint` at **`32.57 GiB`** (`25.47 GiB` load / `24.48 GiB` planned), vs `34.27 GiB` (`genie+dflash2` `bf16`; `26.48 GiB` load / `28.25 GiB` planned), `34.97 GiB` (`genie+dflash2 (hqk4v3)`; `25.47 GiB` load / `24.48 GiB` planned), and `35.45 GiB` (`genie+dflash2 (splash config)` `int8`; `26.50 GiB` load / `25.89 GiB` planned).
> - **`*` `300s` turn-boundary & paired per-turn breakdown**: `genie+dflash2 (hqk4v3)` (`14` profiling turns) stops right before Turn 21 (`44.6K` cold-prefill subagent turn), which is why its raw `TTFT p90` (`14,784 ms`) and `Cache Hit` (`96.6%`) exclude that cold turn. Across the exact paired `14` turns (`[07..20]`), `genie+dflash2 (hqk4v3)` beats `genie+dflash2` (`bf16` factory) in median TTFT by **`-13.8%`** (`4,656` vs `5,403 ms`) and total TTFT by **`-9.3%`** (`105.6` vs `116.4 s`), winning TTFT on `13/14` turns. Across the exact paired `15` turns (`[07..21]`), `genie+dflash2 (hqk4v3, splash config)` beats `genie+dflash2 (splash config)` (`int8`) in Per-User speed by **`+8.0%`** (`70.47` vs `65.24 tok/s`), lowers `peak_phys_footprint` by **`-2.88 GiB`** (`32.57` vs `35.45 GiB`), and stays within `0.8%` paired total latency (`419.1` vs `415.7 s`); `int8` finished Turn 21 `~3s` earlier and fit Turn 22 (`2,192` tokens) inside the `300s` window (`16` requests / `34.54` Output tok/s).

#### Qwen4-35B-A3B (4-bit Hybrid MoE) — Full AgentX (`900s / c = 2 / 128K / T = 0.6`)

Sorted descending by `Valid Per-User (tok/s)` (`0` errors; all seven rows are full `900s` steady-state runs; shared `mlx-community/Qwen4-35B-A3B-4bit`, `kapitsa` native [`nace-ai/Qwen4-35B-A3B-MLX-4bit`](https://huggingface.co/nace-ai/Qwen4-35B-A3B-MLX-4bit) mixed 4/8-bit with built-in MTP depth 2, and `llama.cpp` `UD-Q4_K_M`; `genie` and `splash` run [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (`BF16`) with `8 GiB` SSD prefix caching while `omlx` and `llama.cpp` run without speculative decoding). Raw AIPerf columns are reported verbatim alongside `Valid Per-User (Goodput p50)`, which applies the exact same AIPerf `p50` across all `N` turns while counting collapsed zero-reasoning turns as `0` usable tokens (`†`):

| Engine | Config Basis | Valid Per-User (tok/s) | Raw Per-User (tok/s) | Output (tok/s) | TTFT p50 / p90 (ms) | ITL p50 / p90 (ms) | Cache Hit | Requests (Err) | Peak RSS (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie+dflash2 (splash config)`** | `int8` KV / `auto` act / `int8` cached / `--mask-eos-on-ignore-eos` / SSD `8g` / `+DFlash2` | **`194.49`** | `194.49` | **`121.45`** | **`408.6`** / **`940.6`** | **`5.14`** / **`7.55`** | `96.5%` | **`147 (0)`** | `11.70` |
| **`genie+dflash2`** | factory (`bf16` KV / `bf16` act / `exact` cached / SSD `8g` / `+DFlash2`, unmasked EOS) | `189.20` | `189.20` | `117.47` | `497.7` / `1,373.4` | `5.29` / `9.24` | `95.3%` | `143 (0)` | **`9.13`** |
| `splash+dflash2` † | factory (`int8` KV / `int8` cached / `bf16` act / `auto` rows / `excludesStopTokens` / SSD `8G` / `+DFlash2`) | `168.37`† | `247.08`† | `131.58`† (`85.28` valid) | `442.8` / `1,088.0` | `4.05`† / `5.93`† | `96.5%` | `153 (0)`† (`91` valid) | `11.66` |
| `splash+dflash2 (genie config)` † | `bf16` KV / `fp32` live / `exact` cached / `bf16` act / `all` rows / `excludesStopTokens` / SSD `8G` / `+DFlash2` | `158.83`† | `218.42`† | `132.39`† (`88.27` valid) | `498.7` / `2,003.6` | `4.58`† / `6.68`† | `95.7%` | `161 (0)`† (`102` valid) | `12.14` |
| `omlx` | factory (`0.8.5`, `bf16` KV / `bf16` act / hot `8GB` + SSD `8GB` write-through / baseline, unmasked EOS) | `129.11` | `129.11` | `79.06` | `868.5` / `2,695.3` | `7.75` / `12.59` | `96.6%` | `102 (0)` | `24.28` |
| `kapitsa+mtp` ‡ | factory (`0.2.45`, `--profile precise`, `fp16` KV / `bf16` act / `exact` cached / SSD `8G` / built-in MTP depth 2, `nace-ai` mixed 4/8-bit) | `119.75`‡ | `119.75`‡ | `56.04`‡ | `978.4` / `2,711.9` | `8.35` / `17.35` | `95.4%` | `109 (0)`‡ | `34.03`‡ |
| `llama.cpp` | factory (`UD-Q4_K_M`, `f16` KV, `-fa auto -np 2 -c 262144`, EOG `-inf`, baseline) | `66.30` | `66.30` | `59.48` | `1,537.9` / `2,968.1` | `15.08` / `22.04` | **`97.9%`** | `55 (0)` | `42.57` |

> **† Long-context output integrity & Goodput adjustment (`Qwen4-35B-A3B`, `> 43K -> 122K` tokens)**: Under `900s` AgentX, `splash v1.7.7` (`26e237f`) collapses on long-context turns starting at `ISL >= 43.9K` (first empty-reasoning turn at `t = 54.3s`, `ISL = 64.8K`): **`62/153` (`40.5%`, `35.2%` of tokens)** in `factory` and **`59/161` (`36.6%`, `33.3%` of tokens)** in `genie config` emit `reasoning_token_count = 0`, skipping `<think>` and copying raw prompt logs. Verbatim copying inflates DFlash2 acceptance from `~2.7` to `~7.0 tok/cycle`, artificially doubling raw decode speed (`400.3` / `354.1 tok/s` median on collapsed turns) while computing the full network. Deterministic greedy (`T = 0`, no speculation, no prefix cache) verification on captured `111K`-token turns confirms `genie` matches official `oMLX / mlx-vlm` with coherent `<think>` reasoning, whereas `splash` matches up to `43.5K` tokens then emits `</think>` at token 0. Simply dropping collapsed turns from `splash` introduces survivorship bias (median ISL drops from `71.9K` to `58.4K`, omitting `66–67%` of `80K–128K` turns with zero penalty; survivor-only `p50` = `200.17` / `191.27 tok/s`, valid TTFT `455.5 / 1,612.6` and `542.9 / 2,959.7 ms`, valid ITL `5.00 / 6.88` and `5.23 / 7.41 ms`, valid Cache Hit `94.5%` / `93.1%`). Counting collapsed turns as `0` usable tokens across all `N` turns yields `Valid Per-User (Goodput p50) = 168.37` / `158.83 tok/s`, `Valid Output = 85.28` / `88.27 tok/s`, and `91` / `102` valid completed turns (shown in `bench-agentx.svg`). In the hardest `80K–128K` prompt bucket (`n = 64–67`), `splash` collapses on `67%` (`45/67`) factory / `66%` (`44/67`) genie-cfg turns, and even against `splash`'s surviving `33–34%` turns `genie` leads (`221.8` vs `208.9 tok/s` in `splash config`; `209.9` vs `203.6 tok/s` in `genie config`). Across all `147` paired turns, `genie+dflash2 (splash config)` ranks **#1 in Valid Per-User (`194.49 tok/s`)**, **#1 in Valid Output (`121.45 tok/s`)**, **#1 in TTFT (`408.6 / 940.6 ms`, winning `124/147` = `84.4%` paired turns)**, and **#1 in Valid Completed (`147`)**, while `genie+dflash2` ranks **#1 in Peak RSS (`9.13 GiB`)**.
>
> **‡ Kapitsa `v0.2.45` (`c3e5420f`) weight layout, built-in MTP, `ignore_eos`, and RSS notes**:
> - **Weights & built-in MTP (no Qwen4 DFlash2)**: `kapitsa` runs its factory `--profile precise` (`fp16` KV / `bf16` act / `exact` state, `--disk-cache 8G`) on [`nace-ai/Qwen4-35B-A3B-MLX-4bit`](https://huggingface.co/nace-ai/Qwen4-35B-A3B-MLX-4bit) (`8-bit` non-expert projections + `4-bit` routed experts + `4-bit g32` PLE, `32.9 GiB`), because community folded `block_inject_weight` layouts fail to load on `v0.2.45` (upstream [`nace-ai/kapitsa#1501`](https://github.com/nace-ai/kapitsa/pull/1501) open). On `Qwen4-35B-A3B`, `kapitsa` hardcodes `Qwen4Exp::block_drafter_ok() = false` (`src/model/qwen4_exp.h:169`) and ignores `--dflash` (`src/engine/engine.cpp:1248`), drafting via its built-in **MTP head (depth 2)** instead of DFlash2 (Qwen4 DFlash2 tracked in [`#1479`](https://github.com/nace-ai/kapitsa/issues/1479) / open PR [`#1540`](https://github.com/nace-ai/kapitsa/pull/1540)).
> - **Output integrity & `ignore_eos` disclosure**: Turn-by-turn checks confirm zero degeneration/collapse (MTP acceptance `1.72–2.52`, median `2.06` tok/cycle across all `109` turns, `0` outliers; thinking matches turn-for-turn). However, Kapitsa's native engine does not honor `ignore_eos = true` (`src/engine/chat.h:50`), so `27/109` turns terminated early with `finish_reason = stop` (`25/109` = `22.9%` OSL mismatch warning, `-10.9%` avg, `-32.3%` fewer decode tokens: `50,444` vs `~74,558` requested), shifting the `900s` budget toward more prefills and lowering `Output tok/s`.
> - **Same-weight head-to-head (`nace-ai/Qwen4-35B-A3B-MLX-4bit`) & RSS**: On the exact same `nace-ai` weights, `genie+dflash2` (factory `bf16` KV / `bf16` act / `exact` cached, `ignore_eos` honored, `0/120` mismatches, `85,925` output tokens) achieves `142.50 tok/s` Per-User, `94.66 tok/s` Output, `481.0 / 1,294.2 ms` TTFT (`p50 / p90`), `7.02 / 9.39 ms` ITL, `96.4%` Cache Hit, and `120 (0)` Requests (`145.63 tok/s` Per-User / `98.81 tok/s` Output / `433.9 / 1,003.6 ms` TTFT / `125 (0)` Requests under `splash config`). Across the `82` exact-match turns (`0%` OSL diff on both, `31,306` output tokens each), `genie+dflash2` leads both TTFT (`439.1` vs `872.1 ms` p50; `747.0` vs `3,200.6 ms` avg) and ITL (`7.16` vs `8.25 ms` p50; `8.25` vs `11.97 ms` avg, as `kapitsa` serializes `c = 2` decode with `0` batched cycles). Peak RSS is not directly comparable: `kapitsa` (`34.03 GiB`) reads weights eagerly into process memory, whereas `genie` (`8.86 GiB` on `nace-ai`, `9.13 GiB` on `mlx-community`) mmaps weights outside RSS.

#### MiniCPM5-15B-A2.5B (4-bit Sparse MoE) — Full AgentX (`900s / c = 2 / 128K / T = 0.6`)

Sorted descending by `Per-User (tok/s)` (full `900s` steady-state runs, no speculative drafter, `ignore_eos = true` honored across all rows):

| Engine | Config Basis | Per-User (tok/s) | Output (tok/s) | TTFT p50 / p90 (ms) | ITL p50 / p90 (ms) | Cache Hit | Requests (Err) | Peak RSS (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie`** | factory (`bf16` KV / `bf16` act / RAM + SSD `8g`, unmasked EOS) | **`66.61`** | **`54.90`** | **`3,546.3`** / **`9,009.2`** | **`15.03`** / **`25.80`** | **`97.8%`** | **`48 (0)`** | **`8.67`** |
| `llama.cpp` | factory (`Q4_K_M`, `f16` KV, `-fa auto`, `-np 2`, EOG `-inf`) | `29.64` | `29.60` | `4,232.5` / `9,312.1` | `34.29` / `55.44` | `97.1%` | `28 (0)` | `26.51` |

#### Inkling-2-Mini (4-bit Looped MoE) — Speculative AgentX (`300s / c = 2 / 128K / T = 0.6`)

Sorted descending by `Per-User (tok/s)` (`llama.cpp` does not support DFlash2 on `inkling2_loop`):

| Engine | Config Basis | Per-User (tok/s) | Output (tok/s) | TTFT p50 / p90 (ms) | ITL p50 / p90 (ms) | Cache Hit | Requests (Err) | Peak RSS (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie+dflash2 (splash config)`** | `int8` KV / `auto` act / `--mask-eos-on-ignore-eos` / SSD `8g` | **`128.26`** | **`80.65`** | **`854.4`** / `2,157.2` | **`7.80`** / **`9.79`** | `96.0%` | **`36 (0)`** | `16.43` |
| `splash+dflash2` | factory (`int8` KV / `bf16` act / `excludesStopTokens` / SSD `8G`) | `119.98` | `77.71` | `1,065.4` / `2,240.8` | `8.34` / `10.47` | `95.9%` | `34 (0)` | **`10.03`** |
| `splash+dflash2 (genie config)` | `bf16` KV / `bf16` act / `all` rows / `excludesStopTokens` / SSD `8G` | `116.89` | `73.61` | `1,048.5` / **`2,067.1`** | `8.56` / `10.49` | `95.9%` | `29 (0)` | `13.44` |
| **`genie+dflash2`** | factory (`bf16` KV / `bf16` act / SSD `8g`, unmasked EOS) | `104.98` | `73.87` | `982.3` / `2,303.3` | `9.53` / `11.02` | `95.9%` | `29 (0)` | `17.96` |
| `mlx-dspark+dflash2` | factory (`bf16` KV / 4-bit drafter / `--max-batch 2`, unmasked EOS) | `43.89` | `20.25` | `2,657.4` / `4,906.6` | `22.80` / `25.58` | **`97.1%`** | `16 (0)` | `15.79` |

#### Qwen3.8-27B (4-bit) — Speculative AgentX (`300s / c = 2 / 128K / T = 0.6`)

Sorted descending by `Per-User (tok/s)`:

| Engine | Config Basis | Per-User (tok/s) | Output (tok/s) | TTFT p50 / p90 (ms) | ITL p50 / p90 (ms) | Cache Hit | Requests (Err) | Peak RSS (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie+dflash2 (splash config)`** | `int8` KV / `auto` W4A8 / `int8` cached / `--mask-eos-on-ignore-eos` / SSD `8g` | **`68.67`** | **`43.88`** | `3,006.9` / `6,858.5` | **`14.56`** / `27.32` | `97.3%` | **`21 (0)`** | `12.89` |
| `splash+dflash2` | factory (`int8` KV / `auto` W4A8 / `int8` cached / ANE / `excludesStopTokens` / SSD `8G`) | `68.01` | `39.64` | **`2,752.7`** / **`6,444.3`** | `14.70` / **`20.59`** | `97.0%` | `19 (0)` | **`10.55`** |
| **`genie+dflash2`** | factory (`bf16` KV / `bf16` `W4A16_MXU` / `exact` cached / SSD `8g`, unmasked EOS) | `63.07` | `32.25` | `3,660.2` / `9,580.6` | `15.86` / `28.11` | `96.9%` | `14 (0)` | `13.51` |
| `splash+dflash2 (genie config)` | `bf16` KV / `bf16` act / `exact` cached / GPU / `excludesStopTokens` / SSD `8G` | `61.23` | `36.78` | `4,129.4` / `13,741.1` | `16.33` / `23.22` | `96.9%` | `18 (0)` | `12.07` |
| `mlx-dspark+dflash2` | factory (`bf16` KV / 4-bit drafter / `--max-batch 2`, unmasked EOS) | `49.49` | `24.25` | `4,537.6` / `21,513.9` | `20.21` / `22.60` | `96.3%` | `15 (0)` | `15.04` |
| `llama.cpp+dflash2` | factory (`f16` KV / `Q8_0` drafter / `-fa auto -np 2`, EOG `-inf`) | `21.20` | `14.19` | `6,852.0` / `13,956.8` | `47.16` / `51.40` | **`97.7%`** | `12 (0)` | `45.50` |

Reproduction commands (replace `<model>` with `minicpm5-15b-a2.5b`, `inkling-2-mini`, or `qwen3.8-27b`, and `<profile>` with `native`, `genie`, `splash`, or `uzu`; run `--list-profiles` to inspect all alignments):

```sh
# Full 900s AgentX steady-state run (MiniCPM5-15B-A2.5B, no speculative drafter)
python3 tools/bench/run.py --model minicpm5-15b-a2.5b --engines genie,llama.cpp   --suites agentx --agentx-duration 900 --agentx-concurrency 2 --context 131072   --profile genie --speculative-mode off --align-concurrency --cooldown-s 30 --skip-build --no-update

# 300s Speculative AgentX probe (Inkling-2-Mini / Qwen3.8-27B)
python3 tools/bench/run.py --model <model> --engines genie   --speculative-mode on --agentx --agentx-duration 300 --agentx-concurrency 2   --profile <profile> --concurrency 2 --cooldown-s 30 --skip-build --no-update
```

---

### NemoChonk-Nano-95B-A7B-Preview (95.2B / 6.7B Latent MoE, `mistral_large5`) — Apple M5 Max

![NemoChonk-Nano-95B-A7B-Preview Benchmark — Apple M5 Max](./assets/diagrams/bench-nemochonk-nano-95b.svg)

`NemoChonk-Nano-95B-A7B-Preview` (`40` layers = `32` rank-3 Gated DeltaProduct + `8` NoPE Sparse-MQA with DSA top-2048 indexer, `28` LatentMoE layers with `E = 512` top-10 clamped `squared_relu` experts, `3`-stream wide residual, native 3-token MoE-MTP, and lazy `30`-layer Pixtral ViT) is evaluated on Apple M5 Max (`64 GiB` UMA, `40` GPU cores, Metal 4) comparing `genie` against `inferrax` (`73e86594`) on the exact shared [`mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ3e-mtp`](https://huggingface.co/mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ3e-mtp) checkpoint (`Q3G64` routed experts + `Q8` trunk + `MXFP4` MTP, `46.6 GiB`), alongside `genie` on lossless [`gpustack/NemoChonk-Nano-95B-A7B-Preview-MLX-4bit-dynamic`](https://huggingface.co/gpustack/NemoChonk-Nano-95B-A7B-Preview-MLX-4bit-dynamic) (`MXFP4` routed experts + `Q6/Q8` trunk, `53.7 GiB`).

#### 1. NemoChonk-Nano-95B-A7B-Preview — Standard Text (`context = 8192`, `c = 1, 2, 4`, `T = 0`)

Sorted ascending by `E2E Latency (s)` (`2048 / Prefill 2048 + 256 / Decode 1×`; `Decode 4×` runs `--concurrency 4 --prefix-cache off`):

| Engine | Config Basis | E2E Latency (s) | Prefill 512 (tok/s / TTFT) | Prefill 2048 (tok/s / TTFT) | Decode 1× (tok/s) | Cached 2K TTFT | Decode 2× / 4× (tok/s) | Peak RSS (GiB) | Greedy Match |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie+mtp`** | factory (`oQ3e-mtp`, `bf16` KV / `bf16` act / exact cached / native 3-tok MTP) | **`5.07`** | `594.9` / `2,196 ms` | `1,018.8` / `3,358 ms` | **`83.62`** (`1.26×`) | `197.89 ms` | **`95.07`** / **`91.03`** | `35.22` | `100.0%` |
| **`genie`** | factory (`oQ3e-mtp`, `bf16` KV / `bf16` act / exact cached, baseline) | `5.82` | `602.3` / `2,210 ms` | **`1,045.9`** / **`3,271 ms`** | `66.31` | `187.72 ms` | `81.14` / `88.43` | `34.86` | `100.0%` |
| `inferrax` | custom (`oQ3e-mtp`, `fp16` KV / `mxfp4` / SLRU `20480 MiB` / `--lookahead 0`) | `5.82` | `584.6` / `1,659 ms` | `775.5` / `4,413 ms` | `80.45` | `4,570.42 ms` | `59.67` / `56.38` | **`25.64`** | `100.0%` |
| `inferrax+mtp` | custom (`oQ3e-mtp`, `fp16` KV / `mxfp4` / SLRU `20480 MiB` / `--lookahead 3`) | `5.83` | **`613.7`** / **`1,509 ms`** | `762.5` / `4,490 ms` | `81.46` (`1.01×`) | `4,459.67 ms` | `60.02` / `61.48` | `25.86` | `100.0%` |
| **`genie+mtp (4bit-dynamic)`** | factory (`4bit-dynamic` `MXFP4` + `Q6/Q8`, `bf16` KV / `bf16` act / native 3-tok MTP) | `6.32` | `489.2` / `2,362 ms` | `838.8` / `4,079 ms` | `66.06` (`1.08×`) | `190.99 ms` | `82.77` / — | `35.25` | `100.0%` |
| **`genie (4bit-dynamic)`** | factory (`4bit-dynamic` `MXFP4` + `Q6/Q8`, `bf16` KV / `bf16` act, baseline) | `6.50` | `537.5` / `2,302 ms` | `879.9` / `3,888 ms` | `61.36` | **`181.03 ms`** | `82.80` / — | `35.35` | `100.0%` |

*\*Note: on `oQ3e-mtp`, warm-pool repetition 2 reaches `96.70 tok/s` (`genie+mtp`) and `79.00 tok/s` (`genie`) for Decode 1×; under `c = 4` with `--prefix-cache off`, Peak RSS is `24.74–26.34 GiB` (`genie`) vs `25.48–25.81 GiB` (`inferrax`).*

#### 2. NemoChonk-Nano-95B-A7B-Preview — Teacher-Forced Perplexity (`genie eval-ppl`, `1,023` tokens)

| Variant | Host | KV Format | Perplexity ↓ | Delta vs 4bit-dynamic | Notes |
| --- | --- | --- | ---: | ---: | --- |
| `4bit-dynamic` | M5 Max (`64 GiB`) | `bf16` | **`10.65`** | ref | `mean_nll = 2.365` (`MXFP4` experts + `Q6/Q8` trunk) |
| `oQ3e-mtp` | M5 Max (`64 GiB`) | `bf16` | `11.11` | `+4.37%` | `mean_nll = 2.408` (`Q3G64` experts + `Q8` trunk) |

#### 3. NemoChonk-Nano-95B-A7B-Preview (`oQ3e-mtp`) — Coding Anti-Collapse Gate (M5 Max)

Evaluated with `humaneval` (`10` items, `c = 2`, `T = 0`, `seed = 42`, paired `item_id` intersection):

| Engine | Suite | Score | Passed / Graded | Aggregate (tok/s) | Repetition Collapse | CJK Drift | Empty Answer |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie`** (baseline) | `humaneval` | `90.0%` | `9 / 10` | `81.7` | `0` | `0` | `0` |
| **`genie+mtp`** (`+0.00 pp`, `1.15×` lat) | `humaneval` | **`90.0%`** | `9 / 10` | **`83.9`** | `0` | `0` | `0` |

Reproduction commands:

```sh
# Standard Text (8K, c=1, 2)
python3 tools/bench/run.py --model nemochonk-nano-95b --engines genie,inferrax \
  --speculative-mode both --genie-spec-method mtp --suites prefill,decode,cached,concurrent \
  --context 8192 --concurrency 2 --align-concurrency --prefix-cache on \
  --inferrax-quant mxfp4 --inferrax-kv-cache fp16 --inferrax-expert-cache-mib 20480 \
  --cooldown-s 30 --skip-build --no-update

# Coding Anti-Collapse Gate (HumanEval, 10 items, c=2, T=0)
python3 tools/bench/run.py --model nemochonk-nano-95b --engines genie \
  --speculative-mode both --genie-spec-method mtp --suites humaneval \
  --eval-max-items 10 --eval-concurrency 2 --eval-temperature 0.0 --eval-seed 42 \
  --context 8192 --concurrency 2 --align-concurrency --skip-build --no-update
```

---

### Muse-Glimmer-1.5-30B (4-bit Dense, `muse_glimmer`) — Apple M5 Max & M2 Ultra

![Muse-Glimmer-1.5-30B (4-bit Dense) Benchmark — Apple M5 Max](./assets/diagrams/bench-muse-glimmer-1.5-30b.svg)

`Muse-Glimmer-1.5-30B` (`52` layers = `39` local SWA-2048 + `13` global NoPE split KV, `50`-layer ViT-G/14 perception encoder, `1M+` native context) is evaluated on Apple M5 Max (`64 GiB` UMA, `40` GPU cores, macOS 26.6.2) comparing `genie` against `splash` (`1.9.0`, `f3e5792c`) on the exact same `gpustack/Muse-Glimmer-1.5-30B-MLX-4bit-dynamic` checkpoint and bundled `BF16` DFlash2 drafter (`meta-models/Muse-Glimmer-1.5-30B-assistant`).

#### 1. Muse-Glimmer-1.5-30B (4-bit Dense) — Standard Text, Concurrent (`8K`, `prefix-cache off`, `T = 0`), Multi-Turn (`8K`, `prefix-cache on`), & Vision (`1024×1024`)

Sorted ascending by `E2E Latency (s)` (`2048 / Prefill 2048 + 256 / Decode 1×`):

| Engine / Config | E2E Latency (s) | Prefill 512 (tok/s / TTFT) | Prefill 2048 (tok/s / TTFT) | Decode 1× (tok/s) | Decode 2× (tok/s) | Decode 4× (tok/s) | Multi-Turn 80% 1× (tok/s) | Vision Cold 1× TTFT (ms) | Vision Decode (tok/s) | Peak RSS (GiB) | Greedy Match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie+dflash2 (splash config)`** | **`5.43`** | `1,132.4` / `843 ms` | **`1,226.9`** / **`2,789 ms`** | **`68.05`** (`2.32×`) | **`117.65`** (`2.68×`) | **`161.15`** (`2.19×`) | **`2,145.4`** | **`3,054`** | `61.23` | **`4.67`** | **`100.0%`** |
| `splash+dflash2 (genie config)` | `6.41` | **`1,290.2`** / **`749 ms`** | `1,162.4` / `2,951 ms` | `55.06` | `42.29` | `66.26` | `1,075.4` | `4,620` | — | `6.89` | `4.2%` |
| **`genie+dflash2`** (factory) | `6.45` | `860.7` / `1,110 ms` | `913.1` / `3,748 ms` | `60.80` (`2.08×`) | `106.63` | `128.35` | `862.6` | `3,566` | **`63.29`** | `5.39` | **`100.0%`** |
| `splash+dflash2` (factory) | `7.91` | `1,283.3` / `753 ms` | `1,146.7` / `2,992 ms` | `41.81` | `43.85` | `73.48` | `1,080.0` | `4,609` | — | `6.87` | `5.0%` |
| **`genie`** (baseline `--no-speculative`) | `11.02` | `796.2` / `1,203 ms` | `898.6` / `3,805 ms` | `29.29` | `47.47` | `78.54` | — | — | — | `7.05` | **`100.0%`** |

#### 2. Muse-Glimmer-1.5-30B — Teacher-Forced Perplexity (`genie eval-ppl`, `2,047` tokens)

| Variant | Host | KV Format | Perplexity ↓ | Delta vs BF16 | Notes |
| --- | --- | --- | ---: | ---: | --- |
| `BF16` upstream | M2 Ultra (`192 GiB`) | `bf16` | **`2.1213`** | ref | `mean_nll = 0.7520` |
| `8bit-dynamic` | M2 Ultra (`192 GiB`) | `bf16` | **`2.1213`** | `+0.004%` | Near-lossless |
| `5bit-dynamic` | M2 Ultra (`192 GiB`) | `bf16` | **`2.1175`** | `-0.175%` | Within noise |
| `4bit-dynamic` | M2 Ultra (`192 GiB`) | `bf16` | `2.1415` | `+0.94%` | Reference quantization delta |
| `4bit-dynamic` | M5 Max (`64 GiB`) | `bf16` | `2.1412` | `+0.94%` | `0.013%` cross-chip delta |
| `4bit-dynamic` | M5 Max (`64 GiB`) | `int8` | `2.1415` | `+0.014%` vs `bf16` KV | Split-KV `int8` verified |

*Long-context `hqk4v3` verification (separate mixed Rust/Metal source + docs corpus on `4bit-dynamic`, M5 Max): `genie eval-ppl` measures `4K` `5.0499` vs `5.0293` (`+0.41%`), `16K` `3.5127` vs `3.4984` (`+0.41%`), and `32K` `2.8499` vs `2.8398` (`+0.36%`, `+0.00357` NLL) — zero drift across `8×` context expansion; `16K` 4-depth needle-in-a-haystack (`10% / 35% / 65% / 90%`, `~16.7K` tokens, DFlash2 active) achieves `4/4` (`100%`) exact 7-digit recall with valid JSON tool-call sanity (`unique_4gram_ratio = 1.0`, `0` repetition collapse).*

#### 3. Muse-Glimmer-1.5-30B (`4bit-dynamic`) — Coding, Math & Multimodal Anti-Collapse Gate (M5 Max)

Evaluated with `genie+dflash2`, `medium` reasoning effort, `seed = 42`, `32` items per suite (`1.13 GiB` Peak RSS):

| Suite | Score | Passed / Graded | Repetition Collapse | Truncated Thinking |
| --- | ---: | ---: | ---: | ---: |
| `humaneval` | **`96.88%`** | `31 / 32` | — | — |
| `math500` | **`90.62%`** | `29 / 32` | `0` | `0` |
| `mmmu-pro` (live 50L ViT-G/14) | **`83.33%`** | `25 / 30` | `0` | — |
| `livecodebench` | **`50.00%`** | `14 / 28` | `0` | — |

---

### Clover-35B-A3B-Preview (Block-Diffusion Hybrid MoE, `clover_moe`) — Dual-Host Speed & 4-Suite Eval

`Clover-35B-A3B-Preview` (`40` layers = `30` BD-GDN + `10` Full GQA, `E=256` top-8 + `1` shared expert, `128K` (`131,072`) native context, text-only) runs native self-speculative decoding (`16`-token BD-GDN preview + `moe_block_coreset` `top_p=0.9` + causal verify) with Roofline concurrency auto-width `W*(c)` (`W=16` at `c=1`, batched AR at `c>=4` unless pinned via `--speculative-max-proposals`).

#### 1. Clover-35B-A3B-Preview — Apple M5 Max (`64 GiB`, `apple10 / metal4`)

| Engine / Variant | Footprint | Prefill 512 (tok/s / TTFT) | Prefill 2048 (tok/s / TTFT) | Cached TTFT | AR Decode 1× (tok/s) | Self-Spec 1× `e=8` (tok/s) | Self-Spec 1× `e=6` (tok/s) | Concurrent 4× (auto `W*(c)`, `e=8` / `e=6`) | Greedy Match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie` (`4bit-dynamic`)** | `19 GiB` | **`4,425.6`** / `201 ms` | **`5,456.4`** / `650 ms` (`2.19×` vs `dllm.cpp`) | **`64.98–66.55 ms`** (`7.14×` faster) | **`117.32`** | **`171.41`** (`1.46×` vs AR, `+68.5%` vs `dllm.cpp`) | **`166.08`** | **`238.37`** / **`250.33`** | `100.0%` |
| **`genie` (`5bit-dynamic`)** | `23 GiB` | `3,590.3` / `248 ms` | `4,605.4` / `770 ms` | `76.52 ms` | `95.67–100.54` | `123.54` (`1.29×` vs AR) | `130.26` | `214.04` / `222.31` | `100.0%` |
| `dllm.cpp` Metal (`Q4_0`, `e=6`) | — | `2,221` | `2,495` | `475.1 ms` | `111.06` | — | `101.73` | unsupported | — |

#### 2. Clover-35B-A3B-Preview — Apple M2 Ultra (`192 GiB`, `apple8 / metal4`, `tier=half_mma`)

| Engine / Variant | Footprint | Prefill 512 (tok/s) | Prefill 2048 (tok/s) | Cached TTFT | AR Decode 1× (tok/s) | Self-Spec 1× (`e=8` / `e=6`) | Concurrent 4× (`e=8` / `e=6`) | Greedy Match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie` (`5bit-dynamic`)** | `23 GiB` | `1,624.2` | `1,913.2` | **`128.75 ms`** | **`80.46`** | **`62.44`** / **`66.73`** | **`154.75`** / **`155.35`** | `100.0%` |
| **`genie` (`8bit-dynamic`)** | `35 GiB` | **`1,642.5`** | **`1,967.0`** | `141.50 ms` | `77.91` | `54.46` / `56.54` | `144.95` / `145.19` | `100.0%` |

#### 3. Clover-35B-A3B-Preview — Dual-Host 4-Suite Paired Anti-Collapse Eval

Evaluated with `50` items per suite (`--context 65536 --eval-temperature 0 --eval-seed 42 --eval-max-tokens 12288`, `entropy` acceptance, `e=8`):

| Host / Variant | HumanEval | MATH-500 | GPQA-Diamond | ZebraLogic | Overall | Rep Collapse | Trunc Think | CJK | Empty |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **M2 Ultra `8bit-dynamic`** *(reference baseline)* | `96.0%` (`48/50`) | `84.0%` (`42/50`) | **`82.0%`** (`41/50`) | `74.0%` (`37/50`) | `84.0%` (`168/200`) | `1` | `12` | `0` | `0` |
| **M2 Ultra `5bit-dynamic`** | **`98.0%`** (`49/50`) | **`86.0%`** (`43/50`) | `78.0%` (`39/50`) | **`78.0%`** (`39/50`) | **`85.0%`** (`170/200`) | `2` | `12` | `0` | `0` |
| **M5 Max `4bit-dynamic`** | `94.0%` (`47/50`) | **`86.0%`** (`43/50`) | `78.0%` (`39/50`) | `74.0%` (`37/50`) | `83.0%` (`166/200`) | `1` | `11` | `0` | `0` |
| **M5 Max `5bit-dynamic`** | `94.0%` (`47/50`) | `84.0%` (`42/50`) | `72.0%` (`36/50`) | `73.47%` (`36/49`)‡ | `80.9%` (`161/199`) | `3` | `15` | `0` | `0` |

*‡ Note: M5 Max `5bit-dynamic` ZebraLogic encountered `1` text `malformed_tool_call` (`36/49` graded).*

---

### Qwen4-35B-A3B (4-bit Hybrid MoE, `qwen4_moe`) — Apple M5 Max

![Qwen4-35B-A3B (4-bit Hybrid MoE) Benchmark — Apple M5 Max](./assets/diagrams/bench-qwen4-35b-a3b.svg)

`Qwen4-35B-A3B` (`30` GDN + `10` block-sparse QSA layers, `256` routed experts top-`8` + `1` shared expert + Per-Layer Embeddings) is evaluated on Apple M5 Max (`64 GiB` UMA, `40` GPU cores, Metal 4) on the shared [`mlx-community/Qwen4-35B-A3B-4bit`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit) (`Q4G64`) checkpoint (`llama.cpp` runs [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) `UD-Q4_K_M`, 2-shard). Both `genie+dflash2` and `splash v1.7.6` pair with [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (`BF16`) under both `--profile genie` (`bf16` KV / `exact` cached states / `bf16` act, pure GPU) and `--profile splash` (`int8` KV / `int8` cached states). `genie` baseline, `omlx 0.8.5` (`dflash_enabled: false`), and `llama.cpp` (`230c2d5d6`) run without speculative decoding.

#### 1. Qwen4-35B-A3B (4-bit) — Standard Text (`context = 16384`, `c = 1, 2, 4, 8`, `T = 0`)

Sorted ascending by `E2E Latency (s)` (`2048 / Prefill 2048 + 256 / Decode 1×`):

| Engine | Config Basis | E2E Latency (s) | Prefill 512 (tok/s / TTFT) | Prefill 2048 (tok/s / TTFT) | Decode 1× (tok/s) | Cached 2K TTFT | Decode 2× / 4× / 8× (tok/s) | Peak RSS (GiB) | Greedy Match |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie+dflash2 (splash config)`** | `int8` KV / `auto` act / `int8` cached / GPU / `+DFlash2` | **`1.76`** | `3,956.9` / `228 ms` | `4,764.2` / `747 ms` | **`193.13`** | `49.73 ms` | `307.18` / `453.45` / `683.28` | `3.55` | `100.0%` |
| `splash+dflash2` | factory (`int8` KV / `int8` cached / `bf16` act / `auto` rows / `+DFlash2`) | `1.80` | **`4,494.6`** / **`201 ms`** | `4,885.5` / `728 ms` | `185.36` | **`21.05 ms`** | **`410.74`** / **`548.78`** / **`761.71`** | **`3.27`** (mmap) | `100.0%` |
| `omlx` | factory (`0.8.5`, `bf16` KV / `bf16` act / custom Metal kernels / baseline) | `1.85` | `3,840.2` / `235 ms` | **`5,696.3`** / **`625 ms`** | `171.60` | `147.62 ms` | `170.68` / `230.76` / `318.10` | `13.82` | `100.0%` |
| **`genie+dflash2`** | factory (`bf16` KV / `bf16` act / `exact` cached / GPU / `+DFlash2`) | `1.85` | `3,859.4` / `234 ms` | `4,357.1` / `817 ms` | `186.12` | `35.60 ms` | `283.73` / `419.01` / `658.50` | `4.67` | `100.0%` |
| `splash+dflash2 (genie config)` | `bf16` KV / `fp32` live / `exact` cached / `bf16` act / `all` rows / `+DFlash2` | `2.01` | `4,108.9` / `220 ms` | `3,943.0` / `903 ms` | `172.24` | `29.72 ms` | `310.12` / `501.39` / `586.17` | **`3.27`** (mmap) | `100.0%` |
| **`genie`** | factory (`bf16` KV / `bf16` act / `exact` cached / GPU / baseline) | `2.25` | `3,874.5` / `233 ms` | `4,430.8` / `803 ms` | `143.13` | `52.63 ms` | `167.78` / `256.96` / `366.94` | `21.82` | `100.0%` |
| `llama.cpp` | factory (`UD-Q4_K_M`, `f16` KV, `-fa auto`, `-np 8`, baseline) | `4.19` | `1,689.5` / `436 ms` | `1,674.1` / `1,732 ms` | `86.19` | `301.14 ms` | `125.00` / `191.61` / `285.26` | `29.86` | `100.0%` |

With prefix caching disabled (`--no-prefix-cache`), `genie+dflash2` reaches `4,665.4 tok/s` Prefill 2048 (`763 ms` TTFT) and `186.76 tok/s` Decode 1× (`1.81 s` E2E, `2.31 GiB` Peak RSS), and `717.10 tok/s` at Decode 8× on `--suites cached,concurrent`; `1024×1024` Vision (`575.0 ms` TTFT / `124.95 tok/s`) matches `100.0%`.

---

### MiniCPM5-15B-A2.5B (4-bit Sparse MoE, `minicpm5_moe`) — Apple M5 Max

![MiniCPM5-15B-A2.5B (4-bit Sparse MoE) Dual-Chip Benchmark — Apple M5 Max & M2 Ultra](./assets/diagrams/bench-minicpm5-15b-a2.5b.svg)

`MiniCPM5-15B-A2.5B` (`openbmb/MiniCPM5-15B-A2.5B-MLX`, `8.6 GiB`, `Q4G128` + `F32` scales/biases; `32 Q / 2 KV` `16:1` GQA, `head_dim = 128`, 28 layers, `128` experts top-`8` + `1` shared expert) is evaluated on Apple M5 Max (`64 GiB` UMA, `40` GPU cores) with `--profile genie` (`bf16` / `f16` KV, no speculative drafter, `--cooldown-s 30`). `genie` loads `openbmb/MiniCPM5-15B-A2.5B-MLX` directly (expanding `G128 -> G64` losslessly at load time); `llama.cpp` runs `MiniCPM5-15B-A2.5B-Q4_K_M.gguf` (`8.5 GiB`, `-fa auto`).

#### 1. MiniCPM5-15B-A2.5B (4-bit) — Standard Text (`context = 16384`, `conc = 8`, `T = 0`)

Sorted ascending by `E2E Latency (s)` (`2048 / Prefill 2048 + 256 / Decode 1×`):

| Engine | Config Basis | E2E Latency (s) | Prefill 512 (tok/s / TTFT) | Prefill 2048 (tok/s / TTFT) | Decode 1× (tok/s) | Cached 4K TTFT | Decode 1× / 4× / 8× (tok/s) | Peak RSS (GiB) | Greedy Match |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie`** | factory (`bf16` KV / `bf16` act) | **`1.57`** | **`6,690.9`** / **`143 ms`** | **`6,436.3`** / **`591 ms`** | **`204.71`** | **`34.32 ms`** | **`199.46`** / **`413.03`** / **`629.65`** | **`2.43`** | `100.0%` |
| `llama.cpp` | factory (`Q4_K_M`, `f16` KV, `-fa auto`, `-np 8`) | `2.33` | `3,003.7` / `245 ms` | `2,117.9` / `1,369 ms` | `188.02` | `37.41 ms` | `168.11` / `319.20` / `432.00` | `21.72` | `100.0%` |

#### 2. MiniCPM5-15B-A2.5B (4-bit) — Multi-Turn Prefix Similarity, Prefix Cache ON, `conc = 8`

Turn-2 prefill throughput on branching prompts sharing `0%`–`80%` prefix (`1×` / `8×` total `tok/s`), sorted descending by `Multi-Turn 80% (8×)`:

| Engine | Config Basis | Multi-Turn 0% (1× / 8× tok/s) | Multi-Turn 20% (1× / 8× tok/s) | Multi-Turn 50% (1× / 8× tok/s) | Multi-Turn 80% (1× / 8× tok/s) | 80% 8× Wall | Peak RSS (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie`** | factory (`bf16` KV / RAM radix) | **`5,400.1`** / **`4,923.1`** | **`5,924.9`** / **`5,703.6`** | **`8,807.4`** / **`8,608.3`** | **`19,591.2`** / **`20,026.3`** | **`1.8 s`** | **`1.60`** |
| `llama.cpp` | factory (`Q4_K_M`, `f16` KV, `-fa auto`) | `2,073.9` / `2,112.5` | `2,699.6` / `2,091.8` | `3,732.2` / `2,119.9` | `8,475.2` / `2,187.2` | `12.2 s` | `21.72` |

Reproduction command:

```sh
python3 tools/bench/run.py --model minicpm5-15b-a2.5b --engines genie,llama.cpp   --suites prefill,decode,cached,concurrent,multiturn --context 16384 --concurrency 8   --conc-levels 1,4,8 --profile genie --speculative-mode off --cooldown-s 30 --skip-build --no-update
```

### MiniCPM5-15B-A2.5B (4-bit Sparse MoE, `minicpm5_moe`) — Apple M2 Ultra (192 GiB Unified Memory, 60 GPU Cores)

#### 1. MiniCPM5-15B-A2.5B (4-bit) — Standard Text (`context = 16384`, `conc = 8`, `T = 0`)

Sorted ascending by `E2E Latency (s)` (`2048 / Prefill 2048 + 256 / Decode 1×`):

| Engine | Config Basis | E2E Latency (s) | Prefill 512 (tok/s / TTFT) | Prefill 2048 (tok/s / TTFT) | Decode 1× (tok/s) | Cached 4K TTFT | Decode 1× / 2× / 4× / 8× (tok/s) | Peak RSS (GiB) | Greedy Match |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie`** | factory (`bf16` KV / `bf16` act) | **`3.18`** | **`1,845.8`** / `517 ms` | `1,403.6` / `2,709 ms` | `148.34` | `163.99 ms` | `136.64` / `162.51` / `232.27` / `308.19` | **`2.39`** | `100.0%` |
| `llama.cpp` | factory (`Q4_K_M`, `f16` KV, `-fa auto`, `-np 8`) | **`3.18`** | `1,625.7` / **`453 ms`** | **`1,404.2`** / **`2,065 ms`** | **`148.49`** | **`47.88 ms`** | **`137.81`** / **`172.55`** / **`243.10`** / **`326.15`** | `12.69` | `100.0%` |

#### 2. MiniCPM5-15B-A2.5B (4-bit) — Multi-Turn Prefix Similarity, Prefix Cache ON, `conc = 8`

Turn-2 prefill throughput on branching prompts sharing `0%`–`80%` prefix (`1×` / `8×` total `tok/s`), sorted descending by `Multi-Turn 80% (8×)`:

| Engine | Config Basis | Multi-Turn 0% (1× / 8× tok/s) | Multi-Turn 20% (1× / 8× tok/s) | Multi-Turn 50% (1× / 8× tok/s) | Multi-Turn 80% (1× / 8× tok/s) | 80% 8× Wall | Peak RSS (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie`** | factory (`bf16` KV / RAM radix) | **`1,336.7`** / **`1,330.2`** | `1,561.8` / **`1,503.7`** | `2,176.0` / **`2,181.4`** | `4,878.7` / **`4,874.4`** | **`7.4 s`** | **`2.39`** |
| `llama.cpp` | factory (`Q4_K_M`, `f16` KV, `-fa auto`, `-np 8`) | `1,325.4` / `1,269.9` | **`1,607.7`** / `1,313.7` | **`2,380.8`** / `1,368.7` | **`5,605.4`** / `1,441.0` | `18.4 s` | `21.43` |

---

### Inkling-2-Mini (4-bit Looped MoE, `inkling2_loop`) — Apple M5 Max

![Inkling-2-Mini (4-bit Looped MoE) Dual-Chip Benchmark — Apple M5 Max & M2 Ultra](./assets/diagrams/bench-inkling2-mini.svg)

`Inkling-2-Mini` uses the exact same aligned text, multi-turn prefix-cache, continuous-batching `+dflash2`, and multimodal vision scenarios as `Qwen3.8-27B` (`context = 8192`, `temperature = 0`, `--cooldown-s 30`). `genie`, `omlx`, `splash`, and `mlx-dspark` share the exact same `mlx-vlm`-compatible `q4-dynamic` checkpoint (including the `BF16` vision tower), and `genie`, `splash`, and `mlx-dspark` share the unquantized **`BF16` DFlash2 drafter** (`incoai/Inkling-2-Mini-DFlash2`, `944 MiB`) across primary rows and SVG charts (`genie` also reports its optional compact **`FP8` drafter** separately in Table 3). `strata` (`strata-inkling 0.1.70`) runs its proprietary `.strata` format (`SQv2-20` default & `M5 EXACT` preserve `100.0%` greedy match; `M5 FAST` uses lossy `INT8 + FP8 KV + Q8/SF4`). `llama.cpp` uses `UD-Q4_K_M` + `mmproj-BF16.gguf` (`-fa auto`, no DFlash2 for `inkling2_loop`). `mlx-lm` and `uzu` do not support `inkling2_loop`.

#### 1. Inkling-2-Mini (4-bit) — Baseline, Prefix Cache OFF, `conc = 8`

Sorted ascending by `E2E Latency (s)`:

| Engine | Config Basis | E2E Latency (s) | Prefill 512 (tok/s / TTFT) | Prefill 2048 (tok/s / TTFT) | Decode 1× (tok/s) | Decode 2× / 4× / 8× (tok/s) | Peak RSS (GiB) | Greedy Match |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `omlx` | factory (`bf16` KV, custom Metal kernels) | **`3.41`** | `3,061.0` / `345 ms` | `3,499.2` / `1198 ms` | **`90.54`** | `94.24` / `143.40` / `175.95` | `6.81` | `100.0%` |
| **`genie`** | factory (`bf16` KV / `bf16` act) | `3.78` | `3,533.1` / `299 ms` | `2,954.1` / `1419 ms` | `82.87` | `111.31` / `177.28` / `311.12` | **`3.18`** | `100.0%` |
| **`genie (splash config)`** | `int8` KV / `int8` W4A8 act | `3.97` | **`3,711.8`** / **`284 ms`** | **`3,927.0`** / **`1067 ms`** | `74.27` | **`117.54`** / **`187.73`** / **`340.51`** | **`3.18`** | `100.0%` |
| `mlx-dspark` | factory (`bf16` KV, `--max-batch 8`) | `4.29` | `1,694.9` / `622 ms` | `1,964.3` / `2134 ms` | `78.75` | `103.77` / `149.81` / `192.97` | `15.54` | `100.0%` |
| `strata` | factory (`.strata` `SQv2-20`, `fp16` KV) | `4.96` | `1,920.2` / `549 ms` | `2,165.5` / `1935 ms` | `63.85` | `90.64` / `130.00` / `199.44` | `6.80` (mmap) | `100.0%` |
| `strata (M5 EXACT)` | `.strata` exact preset (`fp16` KV / `bf16` act) | `5.07` | `1,955.4` / `540 ms` | `2,047.8` / `2047 ms` | `62.87` | `80.91` / `113.40` / `143.73` | `24.66` | `100.0%` |
| `llama.cpp` | factory (`f16` KV, `-fa auto`, `-np 8`) | `11.16` | `527.9` / `1394 ms` | `396.0` / `7324 ms` | `42.73` | `57.81` / `80.44` / `96.02` | `21.94` | `100.0%` |

#### 2. Inkling-2-Mini (4-bit) — Multi-Turn Prefix Similarity, Prefix Cache ON, `conc = 8`

Sorted descending by `Multi-Turn 80% (8×)`:

| Engine | Config Basis | Multi-Turn 0% (1× / 8× tok/s) | Multi-Turn 20% (1× / 8× tok/s) | Multi-Turn 50% (1× / 8× tok/s) | Multi-Turn 80% (1× / 8× tok/s) | 80% 8× Wall | Peak RSS (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie+dflash2 (splash config)`** | `int8` KV / `int8` W4A8 act / `BF16` drafter | `3,173.9` / `3,336.8` | **`4,073.5`** / **`4,007.6`** | `5,311.7` / **`4,987.7`** | `11,399.1` / **`9,233.6`** | **`4.3 s`** | `7.43` |
| **`genie (splash config)`** | `int8` KV / `int8` W4A8 act / dual-pool radix | **`3,859.1`** / **`3,520.2`** | `3,999.6` / `3,990.7` | **`5,421.2`** / `4,914.7` | **`11,609.9`** / `9,110.7` | `4.4 s` | `3.02` |
| **`genie+dflash2`** | factory (`bf16` KV / `BF16` drafter) | `2,905.8` / `3,108.2` | `3,760.8` / `3,648.1` | `4,792.7` / `4,579.0` | `10,424.1` / `8,475.0` | `4.7 s` | `7.43` |
| **`genie`** | factory (`bf16` KV / dual-pool RAM radix) | `3,618.0` / `3,190.5` | `3,760.7` / `3,582.2` | `4,822.5` / `4,172.8` | `10,394.3` / `8,425.2` | `4.8 s` | `3.02` |
| `splash+dflash2` | factory (`int8` KV / `auto` W4A8 / `BF16` drafter) | `2,337.4` / `2,538.5` | `2,473.0` / `2,849.7` | `2,477.6` / `4,277.4` | `2,370.3` / `7,915.1` | `5.1 s` | **`2.92`** (mmap) |
| `splash+dflash2 (genie config)` | `bf16` KV / `bf16` act / GPU / `BF16` drafter | `2,374.6` / `2,448.2` | `2,395.5` / `2,843.0` | `2,433.9` / `4,102.5` | `2,247.4` / `7,268.6` | `5.5 s` | `10.54` |
| `omlx` | factory (`bf16` KV, hot 8GB + SSD 8GB) | `2,276.7` / `2,261.1` | `2,120.7` / `2,503.4` | `3,180.0` / `3,383.4` | `2,698.3` / `5,513.6` | `7.3 s` | `15.92` |
| `mlx-dspark` | factory (`bf16` KV, `--max-batch 8`) | `1,769.4` / `1,540.2` | `1,429.7` / `1,687.3` | `1,375.8` / `2,359.6` | `1,164.7` / `4,411.3` | `9.1 s` | `15.56` |
| `strata+dflash2 (M5 FAST)` | `.strata` `INT8` + `FP8` KV + `Q8/SF4` (lossy, no cross-req radix) | `2,391.6` / `900.1` | `2,505.9` / `917.8` | `2,540.6` / `930.9` | `2,564.2` / `936.7` | `42.8 s` | `24.96` |
| `strata` | factory (`.strata` `SQv2-20`, no cross-req radix) | `2,079.1` / `980.6` | `1,582.2` / `876.5` | `1,653.2` / `878.5` | `1,599.3` / `876.6` | `45.8 s` | `6.49` (mmap) |
| `strata (M5 EXACT)` | `.strata` exact preset (no cross-req radix) | `1,707.0` / `935.6` | `1,726.7` / `925.8` | `1,665.8` / `917.6` | `1,681.1` / `873.5` | `45.9 s` | `24.97` |
| `llama.cpp` | factory (`f16` KV, `-fa auto`, `-cram 8192`) | `414.0` / `368.6` | `392.7` / `370.6` | `387.1` / `366.1` | `393.4` / `369.7` | `71.9 s` | `31.36` |

#### 3. Inkling-2-Mini (4-bit) — Speculative Decoding (`+dflash2`), Prefix Cache OFF, `conc = 8`

Sorted ascending by `E2E Latency (s)`:

| Engine | Config Basis | E2E Latency (s) | Prefill 512 (tok/s / TTFT) | Prefill 2048 (tok/s / TTFT) | Decode 1× (tok/s) | Decode 2× / 4× / 8× (tok/s) | Peak RSS (GiB) | Greedy Match |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie+dflash2`** | factory (`bf16` KV / `bf16` act, shared `BF16` drafter) | **`2.15`** | `3,566.2` / `296 ms` | `3,729.8` / `1124 ms` | `160.41` (`1.94×`) | **`222.03`** / **`302.97`** / `365.56` | `3.76` | `100.0%` |
| **`genie+dflash2 (splash config)`** | `int8` KV / `int8` W4A8 act (shared `BF16` drafter) | `2.31` | **`3,717.5`** / **`284 ms`** | **`3,978.9`** / **`1053 ms`** | `142.31` (`1.92×`) | `220.79` / `300.21` / `372.22` | `3.76` | `100.0%` |
| `splash+dflash2 (genie config)` | `bf16` KV / `bf16` act / `all` rows / GPU (shared `BF16` drafter) | `2.37` | `3,393.8` / `311 ms` | `2,455.3` / `1707 ms` | **`166.91`** | `179.36` / `263.25` / `375.46` | `3.16` (mmap) | `100.0%` |
| **`genie+dflash2 (FP8 drafter)`** | optional `FP8 e4m3` drafter (`bf16` KV / `bf16` act) | `2.57` | `3,458.5` / `305 ms` | `3,368.9` / `1244 ms` | `130.59` | `204.46` / `276.34` / `335.23` | `4.00` | `100.0%` |
| `splash+dflash2` | factory (`int8` KV / `auto` W4A8, shared `BF16` drafter) | `2.78` | `2,363.4` / `446 ms` | `1,924.7` / `2178 ms` | `149.03` | `198.35` / `271.58` / **`398.87`** | **`2.80`** (mmap) | `100.0%` |
| `strata+dflash2 (M5 FAST)` | `.strata` `INT8` + `FP8` KV + `Q8/SF4` (lossy) | `4.14` | `2,743.2` / `385 ms` | `2,702.9` / `1551 ms` | `75.63` (`1.18×`) | `88.81` / `122.58` / `189.85` | `24.80` | `15.0%` (lossy) |
| `mlx-dspark+dflash2` | factory (`bf16` KV, 4-bit drafter, `--max-batch 8`) | `4.79` | `1,655.9` / `637 ms` | `1,396.7` / `3001 ms` | `77.09` (`0.98×`) | `90.50` / `112.29` / `148.34` | `15.75` | `100.0%` |

#### 4. Inkling-2-Mini (4-bit) — Multimodal Vision (`1024×1024`, Cold Different Images & Multi-Turn Reuse)

Sorted descending by `Cold 8×` aggregate `tok/s`:

| Engine | Config Basis | Cold 8× (p50 TTFT / agg tok/s / wall) | Reuse 8× (agg tok/s) | Cold 1× TTFT | Cold Decode (tok/s) | Cold 2× (p50 TTFT / agg tok/s / wall) | Cold 4× (p50 TTFT / agg tok/s / wall) | Reuse T2 TTFT | Peak RSS (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie+dflash2`** | factory (`bf16` KV / shared `BF16` drafter) | `2,257 ms` / **`111.2`** / **`4.6 s`** | **`508.3`** | `290 ms` | `148.27` | **`636 ms`** / **`91.4`** / **`1.4 s`** | `1,201 ms` / **`103.6`** / **`2.5 s`** | `88 ms` | `4.99` |
| **`genie+dflash2 (splash config)`** | `int8` KV / `int8` W4A8 act (shared `BF16` drafter) | `2,254 ms` / `110.3` / **`4.6 s`** | `447.5` | `304 ms` | `138.68` | `679 ms` / `84.3` / `1.5 s` | `1,306 ms` / `96.2` / `2.7 s` | `96 ms` | `5.00` |
| **`genie`** | factory (`bf16` KV / dual-pool radix) | **`2,164 ms`** / `99.1` / `5.2 s` | `368.2` | **`286 ms`** | `76.87` | `705 ms` / `65.8` / `1.9 s` | **`1,143 ms`** / `88.4` / `2.9 s` | **`85 ms`** | **`3.54`** |
| `splash+dflash2` | factory (`int8` KV / `auto` W4A8 / `BF16` drafter) | `2,563 ms` / `95.6` / `5.4 s` | `503.1` | `300 ms` | **`179.22`** | `715 ms` / `84.4` / `1.5 s` | `1,330 ms` / `89.7` / `2.9 s` | `118 ms` | `4.02` (mmap) |
| `splash+dflash2 (genie config)` | `bf16` KV / `bf16` act / GPU / `BF16` drafter | `2,575 ms` / `93.6` / `5.5 s` | `487.5` | `312 ms` | `151.25` | `775 ms` / `78.8` / `1.6 s` | `1,359 ms` / `85.1` / `3.0 s` | `119 ms` | `4.98` (mmap) |
| `omlx` | factory (`bf16` KV, hot 8GB + SSD 8GB) | `4,543 ms` / `70.0` / `7.3 s` | `99.4` | `386 ms` | `86.02` | `882 ms` / `61.1` / `2.1 s` | `2,337 ms` / `62.8` / `4.1 s` | `296 ms` | `10.45` |
| `llama.cpp` | factory (`mmproj-BF16`, `f16` KV, `-fa auto`) | `9,590 ms` / `32.4` / `15.3 s` | `30.8` | `1,344 ms` | `40.63` | `2,420 ms` / `27.1` / `4.6 s` | `4,664 ms` / `30.9` / `8.0 s` | `414 ms` | `32.27` |
| `strata+dflash2 (M5 FAST)` | `.strata` `INT8` + `FP8` KV + `Q8/SF4` (lossy) | `8,917 ms` / `21.2` / `24.1 s` | `20.2` | `1,026 ms` | `36.89` | `2,979 ms` / `17.0` / `7.5 s` | `5,300 ms` / `20.4` / `12.6 s` | `1,187 ms` | `24.37` |
| `strata (M5 EXACT)` | `.strata` exact preset | `12,051 ms` / `19.9` / `25.8 s` | `18.8` | `1,336 ms` | `28.86` | `3,809 ms` / `16.1` / `8.0 s` | `5,587 ms` / `19.9` / `12.8 s` | `1,360 ms` | `23.84` |
| `strata` | factory (`.strata` `SQv2-20`) | `13,697 ms` / `18.1` / `28.3 s` | `17.9` | `1,136 ms` | `33.31` | `4,253 ms` / `14.5` / `8.8 s` | `6,150 ms` / `17.9` / `14.3 s` | `1,480 ms` | `5.46` (mmap) |

---

### Inkling-2-Mini (4-bit Looped MoE, `inkling2_loop`) — Apple M2 Ultra

#### 1. Inkling-2-Mini (4-bit) — Baseline, Prefix Cache OFF, `conc = 8`

Sorted ascending by `E2E Latency (s)`:

| Engine | Config Basis | E2E Latency (s) | Prefill 512 (tok/s / TTFT) | Prefill 2048 (tok/s / TTFT) | Decode 1× (tok/s) | Decode 2× / 4× / 8× (tok/s) | Peak RSS (GiB) | Greedy Match |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `omlx` | factory (`bf16` KV, custom Metal kernels) | **`6.17`** | `871.7` / `1210 ms` | `907.9` / `4616 ms` | **`65.42`** | `70.12` / `105.75` / `123.94` | **`6.80`** | `100.0%`\* |
| **`genie`** | factory (`bf16` KV / `bf16` act) | `6.48` | **`1,080.5`** / **`976 ms`** | **`1,125.7`** / **`3723 ms`** | `54.88` | **`78.23`** / **`116.55`** / **`162.78`** | `15.99` | `100.0%` |
| `mlx-dspark` | factory (`bf16` KV, `--max-batch 8`) | `7.24` | `680.8` / `1550 ms` | `723.4` / `5794 ms` | `58.12` | `73.71` / `103.99` / `143.05` | `15.53` | `100.0%`\* |
| `llama.cpp` | factory (`f16` KV, `-fa auto`, `-np 8`) | `14.93` | `311.2` / `2365 ms` | `309.0` / `9386 ms` | `30.85` | `42.53` / `59.10` / `77.11` | `22.17` | `100.0%` |

*\*Note: on M2 Ultra `Inkling-2-Mini`, `bf16` accumulation has a near-tie logit flip at token 7 across engines (`fp32` verifies `100.0%` parity).*

#### 2. Inkling-2-Mini (4-bit) — Multi-Turn Prefix Similarity, Prefix Cache ON, `conc = 8`

Sorted descending by `Multi-Turn 80% (8×)`:

| Engine | Config Basis | Multi-Turn 0% (1× / 8× tok/s) | Multi-Turn 20% (1× / 8× tok/s) | Multi-Turn 50% (1× / 8× tok/s) | Multi-Turn 80% (1× / 8× tok/s) | 80% 8× Wall | Peak RSS (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie`** | factory (`bf16` KV / dual-pool RAM radix) | **`1,095.7`** / **`1,101.5`** | **`1,366.7`** / **`1,370.7`** | **`1,916.3`** / **`2,009.3`** | **`4,208.9`** / **`4,925.2`** | **`8.2 s`** | `16.17` |
| **`genie+dflash2`** | factory (`bf16` KV / dual-pool RAM radix) | `1,052.3` / `1,055.5` | `1,311.4` / `1,368.4` | `1,840.3` / `2,003.8` | `4,041.5` / `4,897.1` | **`8.2 s`** | `16.94` |
| `omlx` | factory (`bf16` KV, hot 8GB + SSD 8GB) | `888.0` / `880.5` | `857.2` / `1,003.4` | `1,417.7` / `1,414.0` | `1,357.6` / `2,466.2` | `16.3 s` | `15.96` |
| `mlx-dspark` | factory (`bf16` KV, `--max-batch 8`) | `726.5` / `733.7` | `700.6` / `878.0` | `695.1` / `1,256.1` | `696.4` / `2,275.4` | `17.6 s` | **`15.47`** |
| `llama.cpp` | factory (`f16` KV, `-fa auto`, `-cram 8192`) | `298.1` / `281.0` | `299.6` / `282.6` | `297.5` / `284.8` | `299.9` / `286.1` | `92.9 s` | `31.61` |

#### 3. Inkling-2-Mini (4-bit) — Speculative Decoding (`+dflash2`), Prefix Cache OFF, `conc = 8`

Sorted ascending by `E2E Latency (s)`:

| Engine | Config Basis | E2E Latency (s) | Prefill 512 (tok/s / TTFT) | Prefill 2048 (tok/s / TTFT) | Decode 1× (tok/s) | Decode 2× / 4× / 8× (tok/s) | Peak RSS (GiB) | Greedy Match |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie+dflash2`** | factory (`bf16` KV / `bf16` act, `BF16` drafter) | **`4.82`** | **`1,083.3`** / **`974 ms`** | **`1,126.7`** / **`3720 ms`** | **`85.21`** (`1.55×`) | **`96.60`** / **`113.32`** / **`158.80`** | `16.48` | `100.0%`\* |
| `mlx-dspark+dflash2` | factory (`bf16` KV, 4-bit drafter, `--max-batch 8`) | `6.45` | `688.3` / `1533 ms` | `724.4` / `5785 ms` | `70.66` (`1.22×`) | `73.44` / `104.20` / `143.42` | **`15.68`** | `100.0%` |

#### 4. Inkling-2-Mini (4-bit) — Multimodal Vision (`1024×1024`, Cold Different Images & Multi-Turn Reuse)

Sorted descending by `Cold 8×` aggregate `tok/s`:

| Engine | Config Basis | Cold 8× (p50 TTFT / agg tok/s / wall) | Reuse 8× (agg tok/s) | Cold 1× TTFT | Cold Decode (tok/s) | Cold 2× (p50 TTFT / agg tok/s / wall) | Cold 4× (p50 TTFT / agg tok/s / wall) | Reuse T2 TTFT | Peak RSS (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie`** | factory (`bf16` KV / dual-pool radix) | **`5,338 ms`** / **`48.3`** / **`10.6 s`** | `139.8` | **`964 ms`** | `51.05` | **`1,649 ms`** / `37.2` / `3.4 s` | **`2,860 ms`** / **`43.3`** / **`5.9 s`** | **`229 ms`** | `16.19` |
| **`genie+dflash2`** | factory (`bf16` KV / dual-pool radix) | `7,999 ms` / `47.2` / `10.8 s` | **`148.7`** | `981 ms` | **`76.07`** | `2,050 ms` / **`39.6`** / **`3.2 s`** | `4,023 ms` / `42.1` / `6.1 s` | `235 ms` | `17.00` |
| `omlx` | factory (`bf16` KV, hot 8GB + SSD 8GB) | `10,728 ms` / `35.7` / `14.3 s` | `75.8` | `1,180 ms` | `61.24` | `2,470 ms` / `31.2` / `4.1 s` | `5,081 ms` / `34.8` / `7.4 s` | `352 ms` | **`10.43`** |
| `llama.cpp` | factory (`mmproj-BF16`, `f16` KV, `-fa auto`) | `14,087 ms` / `22.1` / `22.4 s` | `21.8` | `2,071 ms` | `26.81` | `3,854 ms` / `17.3` / `7.2 s` | `7,291 ms` / `19.9` / `12.5 s` | `607 ms` | `32.80` |

---

### Qwen3.8-27B (4-bit) — Apple M5 Max (64 GiB Unified Memory, 40 GPU Cores)

![Qwen3.8-27B (4-bit) Benchmark](./assets/diagrams/bench-qwen3.8-27b.svg)

#### 1. Qwen3.8-27B (4-bit) — Baseline, Prefix Cache OFF, `conc = 8`

Sorted ascending by `E2E Latency (s)` (`2048 / Prefill 2048 + 256 / Decode 1×`):

| Engine | Config Basis | E2E Latency (s) | Prefill 512 (tok/s / TTFT) | Prefill 2048 (tok/s / TTFT) | Decode 1× (tok/s) | Decode 2× / 4× / 8× (tok/s) | Peak RSS (GiB) | Greedy Match |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie`** | factory (`bf16` KV / `bf16` act) | **`9.54`** | `1,046.7` / `890 ms` | `1,011.1` / `3549 ms` | **`34.06`** | **`58.32`** / **`102.01`** / **`172.04`** | **`4.47`** | `100.0%` |
| **`genie (splash config)`** | `int8` KV / `int8` W4A8 act | `9.89` | **`1,256.0`** / **`742 ms`** | **`1,337.8`** / **`2682 ms`** | `30.61` | `54.51` / `95.37` / `167.97` | `4.48` | `100.0%` |
| `mlx-dspark` | factory (`bf16` KV, `--max-batch 8`) | `10.01` | `827.1` / `1127 ms` | `857.0` / `4187 ms` | `33.61` | `52.92` / `90.27` / `152.95` | `14.57` | `100.0%` |
| `omlx` | factory (`bf16` KV, custom Metal kernels) | `10.25` | `935.4` / `996 ms` | `955.2` / `3756 ms` | `31.60` | `49.98` / `87.57` / `134.93` | `6.23` | `100.0%` |
| `mlx-lm` | factory (`bf16` KV) | `10.25` | `727.9` / `1280 ms` | `792.1` / `4530 ms` | `33.39` | `57.83` / `82.73` / `95.16` | `14.54` | `100.0%` |
| `llama.cpp` | factory (`f16` KV, `-fa auto`, `-np 8`) | `13.25` | `438.7` / `1678 ms` | `510.2` / `5684 ms` | `27.73` | `35.33` / `65.86` / `110.98` | `24.50` | `100.0%` |

#### 2. Qwen3.8-27B (4-bit) — Multi-Turn Prefix Similarity, Prefix Cache ON, `conc = 8`

Turn-2 prefill throughput on `~3900`-token branching prompts sharing `0%`–`80%` prefix (`1×` / `8×` total `tok/s`), sorted descending by `Multi-Turn 80% (8×)`:

| Engine | Config Basis | Multi-Turn 0% (1× / 8× tok/s) | Multi-Turn 20% (1× / 8× tok/s) | Multi-Turn 50% (1× / 8× tok/s) | Multi-Turn 80% (1× / 8× tok/s) | 80% 8× Wall | Peak RSS (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie+dflash2 (splash config)`** | `int8` KV / `int8` W4A8 act / `int8` cached state | `1,515.5` / `1,345.5` | `1,323.2` / `1,216.1` | `2,241.9` / **`2,249.5`** | **`5,403.0`** / **`4,973.7`** | **`6.7 s`** | `16.44` |
| **`genie (splash config)`** | `int8` KV / `int8` W4A8 act / `int8` cached state | `1,503.4` / `1,287.5` | `1,441.1` / `1,368.0` | `2,158.2` / `2,176.5` | `4,814.6` / `4,653.6` | `7.1 s` | `16.29` |
| **`genie+dflash2 (uzu config)`** | `uzu` checkpoint + DFlash2 (`bf16` KV / GPU) | `1,480.7` / `1,423.2` | **`1,703.0`** / **`1,497.9`** | **`2,348.1`** / `2,174.0` | `5,150.4` / `4,595.4` | `7.1 s` | `12.36` |
| `splash+dflash2` | factory (`int8` KV / `int8` cached states) | **`1,520.9`** / **`1,471.7`** | `1,351.5` / `1,429.3` | `1,269.2` / `2,130.0` | `1,239.6` / `3,825.8` | `8.7 s` | **`3.97`** (mmap) |
| **`genie+dflash2`** | factory (`bf16` KV / RAM radix) | `997.3` / `909.5` | `1,048.8` / `989.9` | `1,582.4` / `1,553.0` | `3,618.2` / `3,373.8` | `9.8 s` | `13.49` |
| **`genie`** | factory (`bf16` KV / RAM radix) | `991.0` / `893.1` | `983.2` / `968.3` | `1,529.7` / `1,510.3` | `3,332.0` / `3,281.3` | `10.1 s` | `12.87` |
| `splash+dflash2 (genie config)` | `bf16` KV / `exact` cached states / GPU | `1,040.2` / `992.4` | `904.4` / `1,010.5` | `847.0` / `1,430.7` | `837.0` / `2,598.0` | `12.8 s` | `11.14` |
| `omlx+dflash2` | factory (`bf16` KV, hot 8GB + SSD 8GB) | `825.2` / `784.5` | `744.5` / `865.6` | `1,378.5` / `1,394.0` | `1,330.2` / `2,287.6` | `14.5 s` | `18.89` |
| `omlx` | factory (`bf16` KV, hot 8GB + SSD 8GB) | `830.6` / `806.0` | `745.8` / `746.3` | `1,369.7` / `1,392.6` | `1,326.0` / `1,377.4` | `24.1 s` | `15.98` |
| `mlx-dspark` | factory (`bf16` KV, 8192 rungs) | `868.4` / `739.8` | `709.7` / `738.1` | `743.6` / `747.4` | `752.7` / `745.1` | `44.5 s` | `14.59` |
| `mlx-lm` | factory (`bf16` KV, 10 LRU slots) | `748.0` / `705.2` | `699.8` / `704.8` | `677.3` / `710.8` | `701.9` / `716.3` | `46.3 s` | `14.54` |
| `llama.cpp` | factory (`f16` KV, `-cram 8192`) | `554.1` / `463.5` | `467.6` / `443.7` | `466.2` / `443.5` | `455.0` / `453.0` | `58.6 s` | `33.78` |

#### 3. Qwen3.8-27B (4-bit) — Speculative Decoding (`+dflash2`), Prefix Cache OFF, `conc = 8`

Sorted ascending by `E2E Latency (s)`:

| Engine | Config Basis | E2E Latency (s) | Prefill 512 (tok/s / TTFT) | Prefill 2048 (tok/s / TTFT) | Decode 1× (tok/s) | Decode 2× / 4× / 8× (tok/s) | Peak RSS (GiB) | Greedy Match |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie+dflash2 (splash config)`** | `int8` KV / `int8` W4A8 act | **`4.16`** | `1,377.5` / `677 ms` | **`1,455.6`** / **`2465 ms`** | **`92.96`** (`3.04×`) | **`165.62`** / **`263.29`** / `293.82` | `6.28` | `100.0%` |
| `splash+dflash2` | factory (`int8` KV / `auto` W4A8 / `auto` rows) | `4.54` | **`1,406.0`** / **`663 ms`** | `1,356.3` / `2645 ms` | `84.50` | `161.17` / `238.58` / **`310.70`** | `4.68` (mmap) | `100.0%` |
| **`genie+dflash2`** | factory (`bf16` KV / `bf16` act) | `5.05` | `1,081.6` / `862 ms` | `1,015.4` / `3534 ms` | `84.40` (`2.48×`) | `154.61` / `218.11` / `245.59` | `6.33` | `100.0%` |
| `splash+dflash2 (genie config)` | `bf16` KV / `bf16` act / `all` rows / GPU | `5.32` | `772.8` / `1206 ms` | `884.4` / `4057 ms` | `85.12` | `134.51` / `197.27` / `197.11` | **`4.46`** (mmap) | `100.0%` |
| `omlx+dflash2` | factory (`bf16` KV, custom Metal kernels) | `6.04` | `933.7` / `998 ms` | `977.9` / `3669 ms` | `64.87` (`2.05×`) | `93.07` / `153.83` / `182.25` | `9.79` | `100.0%` |
| `mlx-dspark+dflash2` | factory (`bf16` KV, 4-bit drafter, `--max-batch 8`) | `7.08` | `1,116.2` / `835 ms` | `695.9` / `5156 ms` | `61.94` (`1.84×`) | `66.96` / `67.41` / `67.58` | `14.94` | `100.0%` |
| `llama.cpp+dflash2` | factory (`f16` KV, `Q8_0` drafter) | `9.18` | `429.6` / `1713 ms` | `497.3` / `5831 ms` | `50.62` (`1.83×`) | `70.04` / `60.81` / `74.79` | `28.23` | `100.0%` |

#### 4. Qwen3.8-27B — Same-Model PK on `uzu` Checkpoint (`trymirai/Qwen3.8-27B-M`), Prefix Cache OFF, `conc = 1`

`genie` natively supports `uzu` Block-32 Hadamard weights, so both engines load the exact same `trymirai/Qwen3.8-27B-M` checkpoint directory (`bf16` KV / `bf16` act / `fp32` GDN / pure GPU); `genie+dflash2 (uzu config)` pairs the shared `dflash2-bf16` drafter and `genie+dflash2 (uzu bundled)` loads the checkpoint's bundled 4-bit Weaver speculator directly:

| Engine | Config Basis | E2E Latency (s) | Prefill 512 (tok/s / TTFT) | Prefill 2048 (tok/s / TTFT) | Decode 1× (tok/s) | Decode 2× / 4× / 8× (tok/s) | Peak RSS (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie+dflash2 (uzu config)`** | `uzu` checkpoint + DFlash2-BF16 (`bf16`, GPU) | **`3.74`** | **`1,525.5`** / **`583 ms`** | **`1,561.9`** / **`2270 ms`** | **`105.36`** (`3.33×`) | **`174.98`** / **`281.49`** / **`308.48`** | `4.66` |
| **`genie+dflash2 (uzu bundled)`** | `uzu` checkpoint + bundled 4-bit Weaver (`bf16`, GPU) | `4.78` | `1,215.7` / `731 ms` | `1,309.0` / `2708 ms` | `79.51` (`2.51×`) | `108.50` / `159.63` / `201.47` | `3.05` |
| `uzu (bundled df2)` | factory (`uzu` checkpoint + bundled `16`-node spec) | `5.17` | `1,359.7` / `685 ms` | `1,189.8` / `3016 ms` | `74.14` |  | `15.45` |
| `genie (uzu config)` | `uzu` checkpoint baseline (`bf16`, no spec) | `9.46` | `1,401.5` / `634 ms` | `1,497.8` / `2367 ms` | `31.64` | `56.22` / `103.78` / `186.72` | **`2.86`** |

*(Note: `uzu` uses a single `Mutex<ChatSession>` and serializes concurrent requests, so `Decode 2× / 4× / 8×` is omitted.)*

#### 5. Qwen3.8-27B (4-bit) — Multimodal Vision (`1024×1024`, Cold Different Images & Multi-Turn Reuse)

`max_tokens = 64`, `temperature = 0`, `ctx = 8192`, sorted descending by `Cold 8×` aggregate `tok/s` (`genie`, `splash`, and `omlx` share the exact same MLX 4-bit VLM directory; `llama.cpp` uses `UD-Q4_K_M.gguf` + `mmproj-BF16.gguf`; `mlx-lm`, `mlx-dspark`, and `uzu` lack `image_url` support):

| Engine | Config Basis | Cold 8× (p50 TTFT / agg tok/s / wall) | Reuse 8× (agg tok/s) | Cold 1× TTFT | Cold Decode (tok/s) | Cold 2× (p50 TTFT / agg tok/s / wall) | Cold 4× (p50 TTFT / agg tok/s / wall) | Reuse T2 TTFT | Peak RSS (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie+dflash2 (splash config)`** | `int8` KV / `int8` W4A8 act / `int8` cached state | **`6,906 ms`** / **`40.7`** / **`12.6 s`** | **`288.9`** | **`1,014 ms`** | **`105.26`** | **`1,451 ms`** / **`46.4`** / **`2.8 s`** | **`3,002 ms`** / **`46.6`** / **`5.5 s`** | **`103 ms`** | `10.03` |
| `splash+dflash2` | factory (`int8` KV / `auto` W4A8) | `7,214 ms` / `36.1` / `14.2 s` | `281.9` | `1,142 ms` | `95.96` | `1,906 ms` / `37.4` / `3.4 s` | `3,589 ms` / `38.5` / `6.7 s` | `113 ms` | `5.27` (mmap) |
| **`genie+dflash2`** | factory (`bf16` KV / `bf16` act) | `9,256 ms` / `30.8` / `16.6 s` | `228.0` | `1,496 ms` | `90.83` | `2,256 ms` / `33.2` / `3.9 s` | `4,405 ms` / `32.2` / `8.0 s` | `123 ms` | `12.56` |
| `omlx+dflash2` | factory (`bf16` KV, hot 8GB + SSD 8GB) | `14,330 ms` / `28.7` / `17.8 s` | `104.8` | `1,712 ms` | `63.01` | `3,840 ms` / `24.1` / `5.3 s` | `6,861 ms` / `28.8` / `8.9 s` | `279 ms` | `17.16` |
| `splash+dflash2 (genie config)` | `bf16` KV / `bf16` act / GPU | `9,441 ms` / `28.4` / `18.0 s` | `221.8` | `1,568 ms` | `87.46` | `2,610 ms` / `29.6` / `4.3 s` | `4,851 ms` / `29.5` / `8.7 s` | `174 ms` | **`4.57`** (mmap) |
| `omlx` | factory (`bf16` KV, hot 8GB + SSD 8GB) | `14,304 ms` / `28.2` / `18.2 s` | `84.5` | `1,959 ms` | `31.22` | `3,441 ms` / `21.6` / `5.9 s` | `6,880 ms` / `26.2` / `9.8 s` | `302 ms` | `16.87` |
| **`genie`** | factory (`bf16` KV / `bf16` act) | `10,158 ms` / `25.1` / `20.4 s` | `145.6` | `1,560 ms` | `32.55` | `2,071 ms` / `26.0` / `4.9 s` | `4,481 ms` / `25.9` / `9.9 s` | `116 ms` | `9.84` |
| `llama.cpp` | factory (`mmproj-BF16`, `f16` KV) | `18,523 ms` / `22.2` / `23.0 s` | `21.0` | `2,489 ms` | `27.91` | `4,362 ms` / `16.5` / `7.7 s` | `8,916 ms` / `20.0` / `12.8 s` | `482 ms` | `33.11` |
| `llama.cpp+dflash2` | factory (`mmproj-BF16`, `Q8_0` drafter) | `18,730 ms` / `20.3` / `25.3 s` | `21.1` | `2,805 ms` | `45.85` | `4,778 ms` / `18.4` / `7.0 s` | `9,062 ms` / `18.8` / `13.6 s` | `510 ms` | `37.39` |

---

### Qwen3.8-27B (4-bit) — Apple M2 Ultra (192 GiB Unified Memory, 76 GPU Cores)

#### 1. Qwen3.8-27B (4-bit) — Baseline, Prefix Cache OFF, `conc = 8`

Sorted ascending by `E2E Latency (s)`:

| Engine | Config Basis | E2E Latency (s) | Prefill 512 (tok/s / TTFT) | Prefill 2048 (tok/s / TTFT) | Decode 1× (tok/s) | Decode 2× / 4× / 8× (tok/s) | Peak RSS (GiB) | Greedy Match |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie`** | factory (`bf16` KV / `bf16` act) | **`13.62`** | **`329.4`** / **`2829 ms`** | **`327.3`** / **`10964 ms`** | `34.79` | `38.17` / **`67.15`** / **`103.60`** | `17.16` | `100.0%` |
| `mlx-dspark` | factory (`bf16` KV, `--max-batch 8`) | `14.51` | `259.5` / `3592 ms` | `284.2` / `12624 ms` | `35.07` | `39.17` / `55.56` / `87.17` | `14.61` | `100.0%` |
| `mlx-lm` | factory (`bf16` KV) | `16.49` | `216.3` / `4309 ms` | `225.0` / `15944 ms` | `34.65` | **`43.03`** / `48.69` / `52.13` | **`14.52`** | `100.0%` |
| `omlx` | factory (`bf16` KV, custom Metal kernels) | `16.80` | `217.3` / `4288 ms` | `212.7` / `16866 ms` | **`35.68`** | `38.16` / `57.04` / `78.09` | `15.79` | `100.0%`\* |
| `llama.cpp` | factory (`f16` KV, `-fa auto`, `-np 8`) | `19.56` | `191.3` / `3848 ms` | `208.3` / `13923 ms` | `26.31` | `29.14` / `53.67` / `90.33` | `24.49` | `100.0%` |

*\*Note: on M2 Ultra, `omlx`'s `<think>` parser retained a single leading newline (`\n`) before an otherwise token-for-token identical greedy output.*

#### 2. Qwen3.8-27B (4-bit) — Multi-Turn Prefix Similarity, Prefix Cache ON, `conc = 8`

Sorted descending by `Multi-Turn 80% (8×)`:

| Engine | Config Basis | Multi-Turn 0% (1× / 8× tok/s) | Multi-Turn 20% (1× / 8× tok/s) | Multi-Turn 50% (1× / 8× tok/s) | Multi-Turn 80% (1× / 8× tok/s) | 80% 8× Wall | Peak RSS (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie`** | factory (`bf16` KV / RAM radix) | **`334.3`** / **`334.4`** | **`392.1`** / **`392.0`** | **`609.6`** / **`602.2`** | **`1,352.6`** / **`1,357.0`** | **`24.4 s`** | `27.63` |
| **`genie+dflash2`** | factory (`bf16` KV / RAM radix) | `330.2` / `330.2` | `383.2` / `386.5` | `597.0` / `589.6` | `1,324.4` / `1,325.7` | `25.0 s` | `29.40` |
| **`genie+dflash2 (uzu config)`** | `uzu` checkpoint + DFlash2 (`bf16` KV / RAM radix) | `310.4` / `309.7` | `370.4` / `367.2` | `596.8` / `568.7` | `1,310.5` / `1,263.8` | `25.9 s` | `28.50` |
| `omlx+dflash2` | factory (`bf16` KV, hot 8GB + SSD 8GB) | `211.2` / `204.4` | `207.7` / `244.1` | `385.3` / `391.2` | `401.7` / `694.9` | `47.7 s` | `26.28` |
| `omlx` | factory (`bf16` KV, hot 8GB + SSD 8GB) | `211.9` / `203.8` | `208.1` / `215.3` | `390.3` / `389.7` | `407.1` / `406.7` | `81.5 s` | `25.03` |
| `mlx-dspark` | factory (`bf16` KV, 8192 rungs) | `297.2` / `292.4` | `285.4` / `290.1` | `302.4` / `288.7` | `285.3` / `290.1` | `114.2 s` | `14.54` |
| `mlx-lm` | factory (`bf16` KV, 10 LRU slots) | `225.9` / `228.0` | `225.7` / `228.3` | `225.7` / `228.5` | `225.8` / `228.7` | `144.9 s` | **`14.52`** |
| `llama.cpp` | factory (`f16` KV, `-cram 8192`) | `213.9` / `206.4` | `212.0` / `205.0` | `212.1` / `206.4` | `211.8` / `208.6` | `127.4 s` | `33.03` |

#### 3. Qwen3.8-27B (4-bit) — Speculative Decoding (`+dflash2`), Prefix Cache OFF, `conc = 8`

Sorted ascending by `E2E Latency (s)`:

| Engine | Config Basis | E2E Latency (s) | Prefill 512 (tok/s / TTFT) | Prefill 2048 (tok/s / TTFT) | Decode 1× (tok/s) | Decode 2× / 4× / 8× (tok/s) | Peak RSS (GiB) | Greedy Match |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie+dflash2`** | factory (`bf16` KV / `bf16` act) | **`10.37`** | **`333.6`** / **`2794 ms`** | **`328.0`** / **`10940 ms`** | **`62.00`** (`1.78×`) | **`72.27`** / **`59.32`** / **`86.72`** | `18.93` | `100.0%` |
| `mlx-dspark+dflash2` | factory (`bf16` KV, 4-bit drafter, `--max-batch 8`) | `12.38` | `268.6` / `3470 ms` | `280.3` / `12802 ms` | `50.42` (`1.44×`) | `52.64` / `51.57` / `50.07` | **`16.62`** | `100.0%` |
| `llama.cpp+dflash2` | factory (`f16` KV, `Q8_0` drafter) | `16.28` | `188.5` / `3905 ms` | `204.0` / `14214 ms` | `41.04` (`1.56×`) | `52.96` / `53.14` / `54.98` | `28.23` | `100.0%` |
| `omlx+dflash2` | factory (`bf16` KV, custom Metal kernels) | `16.45` | `214.7` / `4340 ms` | `211.7` / `16945 ms` | `37.77` (`1.06×`) | `39.66` / `48.18` / `55.83` | `17.33` | `100.0%`\* |

#### 4. Qwen3.8-27B — Same-Model PK on `uzu` Checkpoint (`trymirai/Qwen3.8-27B-M`), Prefix Cache OFF, `conc = 1`

| Engine | Config Basis | E2E Latency (s) | Prefill 512 (tok/s / TTFT) | Prefill 2048 (tok/s / TTFT) | Decode 1× (tok/s) | Decode 2× / 4× / 8× (tok/s) | Peak RSS (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie+dflash2 (uzu config)`** | `uzu` checkpoint + DFlash2 (`bf16`, GPU) | **`10.06`** | **`315.4`** / **`2819 ms`** | **`310.0`** / **`11437 ms`** | **`74.14`** (`2.31×`) | **`73.13`** / `67.89` / `113.09` | `17.35` |
| `uzu (bundled df2)` | factory (`uzu` checkpoint + bundled `8`-node spec) | `11.38` | `292.9` / `3182 ms` | `293.5` / `12225 ms` | `58.20` |  | **`14.93`** |
| `genie (uzu config)` | `uzu` checkpoint baseline (`bf16`, no spec) | `14.61` | `311.6` / `2853 ms` | `308.2` / `11503 ms` | `32.16` | `38.83` / **`73.74`** / **`126.81`** | `15.59` |

#### 5. Qwen3.8-27B (4-bit) — Multimodal Vision (`1024×1024`, Cold Different Images & Multi-Turn Reuse)

Sorted descending by `Cold 8×` aggregate `tok/s`:

| Engine | Config Basis | Cold 8× (p50 TTFT / agg tok/s / wall) | Reuse 8× (agg tok/s) | Cold 1× TTFT | Cold Decode (tok/s) | Cold 2× (p50 TTFT / agg tok/s / wall) | Cold 4× (p50 TTFT / agg tok/s / wall) | Reuse T2 TTFT | Peak RSS (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`genie`** | factory (`bf16` KV / `bf16` act) | **`18,381 ms`** / **`15.3`** / **`33.6 s`** | `100.5` | **`3,834 ms`** | `33.47` | **`5,811 ms`** / `12.1` / `10.6 s` | **`9,783 ms`** / **`14.0`** / **`18.3 s`** | `567 ms` | **`22.94`** |
| **`genie+dflash2`** | factory (`bf16` KV / `bf16` act) | `18,611 ms` / `14.9` / `34.3 s` | **`102.9`** | `3,846 ms` | **`51.84`** | `5,886 ms` / **`13.1`** / **`9.8 s`** | `9,785 ms` / `13.7` / `18.6 s` | `563 ms` | `24.61` |
| `llama.cpp` | factory (`mmproj-BF16`, `f16` KV) | `38,593 ms` / `11.7` / `43.6 s` | `11.9` | `5,170 ms` | `26.20` | `9,986 ms` / `9.0` / `14.2 s` | `19,525 ms` / `10.7` / `24.0 s` | **`534 ms`** | `32.70` |
| `llama.cpp+dflash2` | factory (`mmproj-BF16`, `Q8_0` drafter) | `39,304 ms` / `10.7` / `47.7 s` | `11.5` | `5,261 ms` | `37.82` | `10,082 ms` / `10.0` / `12.8 s` | `19,863 ms` / `10.4` / `24.7 s` | `539 ms` | `36.11` |
| `omlx` | factory (`bf16` KV, hot 8GB + SSD 8GB) | `46,422 ms` / `9.9` / `51.4 s` | `53.2` | `5,620 ms` | `34.89` | `11,454 ms` / `9.0` / `14.2 s` | `23,046 ms` / `9.5` / `27.0 s` | `630 ms` | `26.52` |
| `omlx+dflash2` | factory (`bf16` KV, hot 8GB + SSD 8GB) | `46,424 ms` / `9.1` / `56.0 s` | `44.0` | `5,586 ms` | `40.62` | `11,436 ms` / `8.8` / `14.5 s` | `23,115 ms` / `9.1` / `28.3 s` | `611 ms` | `28.38` |

### Cohere Transcribe 2.0 & 2.0 Nano (ASR) — Apple M5 Max (`64 GiB` UMA, Metal 4)

Clean, un-instrumented `tools/bench/run.py --suites asr-samples,open-asr,fleurs,asr-silence,asr-perf` evaluation on **Apple M5 Max (`64 GiB` UMA, 40-core GPU, Metal 4)** using default `dither = 1e-5` (`asr-samples`: 28 clips / 14 languages per model `samples.json`; `open-asr`: 120 paired clips, 20 per subset; `fleurs`: 140 paired clips, 10 per locale; `asr-silence`: 8 digital-zero and `-60 dBFS` clips; `asr-perf`: `5 s` short, `65 s` long, `reps = 3`, `c = 1, 4, 8`):

| Model | Variant | `asr-samples` GT (`Δ vs BF16`) | `10ms` `F1@20ms` (`Drop`) | `open-asr` 120 WER (`Δ vs BF16`) | `fleurs` 140 Err (`Δ vs BF16`) | Silence | Short `p50` (`RTFx`) | Long 65s JSON (`RTFx`) | Long 65s `10ms` (`RTFx`) | Long 65s Align (`RTFx`) | `c = 8` `RTFx` (`p50`) | Peak RSS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Nano` | `bf16` | `11.9457%` (`ref`) | `100.0000%` (`ref`) | `8.7748%` (`ref`) | `6.5509%` (`ref`) | `0.0%` | `15.9 ms` (`608.3x`) | `67.0 ms` (`923.3x`) | `71.3 ms` (`911.4x`) | `60.9 ms` (`1069.7x`) | `1059.9x` (`28.1 ms`) | `1.02 GiB` |
| `Nano` | `8bit-dynamic` | `11.9457%` (`+0.0000 pp`) | `99.8951%` (`+0.0632 pp`) | `8.6939%` (`-0.0809 pp`) | `6.5246%` (`-0.0266 pp`) | `0.0%` | `18.0 ms` (`544.2x`) | `50.6 ms` (`1217.9x`) | `55.3 ms` (`1174.9x`) | `48.3 ms` (`1344.6x`) | `1132.6x` (`26.5 ms`) | `0.18 GiB` |
| `Nano` | `5bit-dynamic` | `12.0362%` (`+0.0905 pp`) | `98.3202%` (`+0.9627 pp`) | `8.6939%` (`-0.0809 pp`) | `6.6561%` (`+0.1065 pp`) | `0.0%` | `17.7 ms` (`558.6x`) | `50.6 ms` (`1218.1x`) | `55.2 ms` (`1177.4x`) | `49.3 ms` (`1320.7x`) | `1108.9x` (`27.3 ms`) | `0.18 GiB` |
| `Nano` | `4bit-dynamic` | `11.7647%` (`-0.1810 pp`) | `98.3202%` (`+1.3887 pp`) | `8.7748%` (`+0.0000 pp`) | `6.5246%` (`-0.0266 pp`) | `0.0%` | `18.1 ms` (`554.2x`) | `50.1 ms` (`1224.4x`) | `55.2 ms` (`1178.4x`) | `48.2 ms` (`1348.2x`) | `1155.1x` (`26.2 ms`) | `0.19 GiB` |
| `2.0` | `bf16` | `11.3122%` (`ref`) | `99.6285%` (`ref`) | `8.4108%` (`ref`) | `5.0776%` (`ref`) | `0.0%` | `44.7 ms` (`220.8x`) | `235.3 ms` (`272.1x`) | `237.8 ms` (`273.4x`) | `137.2 ms` (`473.6x`) | `296.5x` (`101.3 ms`) | `4.21 GiB` |
| `2.0` | `8bit-dynamic` | `11.3122%` (`+0.0000 pp`) | `98.9915%` (`+0.4907 pp`) | `8.4108%` (`+0.0000 pp`) | `5.0776%` (`+0.0000 pp`) | `0.0%` | `45.5 ms` (`220.8x`) | `130.0 ms` (`486.8x`) | `134.5 ms` (`484.0x`) | `83.1 ms` (`781.8x`) | `383.7x` (`78.3 ms`) | `0.28 GiB` |
| `2.0` | `5bit-dynamic` | `11.4932%` (`+0.1810 pp`) | `98.6207%` (`+0.8577 pp`) | `8.4917%` (`+0.0809 pp`) | `5.1302%` (`+0.0532 pp`) | `0.0%` | `44.8 ms` (`225.3x`) | `130.3 ms` (`485.9x`) | `134.4 ms` (`483.5x`) | `83.4 ms` (`779.6x`) | `390.3x` (`76.9 ms`) | `0.28 GiB` |
| `2.0` | `4bit-dynamic` | `11.6742%` (`+0.3620 pp`) | `98.4076%` (`+1.3629 pp`) | `8.2895%` (`-0.1213 pp`) | `5.0776%` (`+0.0000 pp`) | `0.0%` | `41.0 ms` (`247.5x`) | `129.8 ms` (`487.1x`) | `134.2 ms` (`484.4x`) | `83.0 ms` (`783.2x`) | `394.5x` (`76.2 ms`) | `0.28 GiB` |

All 8 checkpoints pass every anti-collapse gate with `0.0%` silence hallucination; zero-copy `mmap` quantized shards stay at `0.18–0.19 GiB` Peak RSS (`Nano`) and `0.28 GiB` Peak RSS (`2.0`).

## Harness Unit Tests

```sh
make test harness
```
