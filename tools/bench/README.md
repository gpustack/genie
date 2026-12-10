# Cross-Engine Benchmark Suite (`tools/bench`)

One-command local benchmark harness comparing **`genie`**, **`kapitsa`**, **`omlx`**, **`llama.cpp`**, **`mlx-lm`**, **`mlx-dspark`**, **`uzu`**, **`splash`**, and **`strata`** — including **baseline vs `+dflash2` speculative decoding**, **multi-turn prefix reuse**, **multimodal vision**, and **AgentX long-horizon coding replay** — on Apple Silicon. See [docs/bench.md](../../docs/bench.md) for full option details and run [`./tools/bench/reproduce.sh`](./reproduce.sh) to reproduce every table and SVG row locally.

## Unified Cache Layout

All target models, DFlash2 drafters, engine checkouts/builds, and benchmark outputs live under `$BENCH_HOME` (default `~/.cache/genie-bench`):

```text
$BENCH_HOME/
├── models/
│   └── <model>/
│       ├── mlx/                    # Shared by genie, mlx-lm, and mlx-dspark (skipped if present)
│       ├── gguf/                   # Shared by llama.cpp and splash (skipped if present)
│       ├── uzu/                    # Used by uzu (bundled target + speculator)
│       ├── genie/                  # Optional converted Q4G64 override for genie
│       ├── dflash2-bf16/           # Shared DFlash2 drafter for genie, mlx-dspark, and splash
│       └── dflash2-gguf/           # llama.cpp GGUF DFlash2 drafter
├── engines/
│   ├── llama.cpp/                  # Cloned/pulled latest source + Metal CMake build
│   ├── mlx-lm/                     # Cloned/pulled latest source + isolated venv
│   ├── mlx-dspark/                 # Cloned/pulled latest source + isolated venv
│   ├── uzu/                        # Cloned/pulled latest source + cargo --release build
│   └── splash/                     # Cloned/pulled latest source + make build
└── results/<timestamp>-<models>/
    ├── summary.md                  # Per-model tables + Cross-Model DFlash2 Summary
    ├── results.json                # Raw timings, dflash2_comparisons, engine SHAs, host metadata
    └── logs/                       # Per-(model, arm) engine server logs
```

## Quick Start

```sh
# Default run (qwen3.8-27b, baseline + DFlash2 across supported engines)
make bench

# Full reproducible suite (8K Text, Multi-Turn, Vision; set RUN_AGENTX=1 for 128K AgentX)
./tools/bench/reproduce.sh

# Multi-model baseline vs +dflash2 comparison
python3 tools/bench/run.py \
  --models qwen3.8-27b,qwen3.5-9b \
  --speculative-mode both \
  --force-drafter

# Dry-run planned build, download, and server commands
python3 tools/bench/run.py \
  --models qwen3.8-27b,qwen3.5-9b \
  --speculative-mode both \
  --dry-run
```

## Sampling & Config Alignment

- **8K suites (`prefill`, `decode`, `cached`, `concurrent`, `multiturn`, `vision`)**: every request sends `"temperature": 0.0` (greedy argmax), verified by lossless `Greedy Match` against each model's `genie` baseline.
- **AgentX (`--agentx`, `128K`, `c = 2`)**: `reproduce.sh` passes identical stochastic sampling parameters (`--agentx-temperature 0.6 --agentx-top-p 0.95 --agentx-top-k 20 --agentx-seed 42`, forwarded as `--extra-inputs '{"temperature":0.6,"top_p":0.95,"top_k":20,"seed":42}'` alongside AIPerf's `ignore_eos=true` and `--random-seed 42`) and aligned server concurrency (`--align-concurrency --concurrency 2`) to every engine.
- **Symmetric config matrix (`--profile native|genie|splash|uzu`)**: bare engine names always denote factory defaults (`--profile native`); aligned arms use `--profile <engine>` and are labeled `(<engine> config)` (for example `--profile splash` for `genie+dflash2 (splash config)`, `--profile genie` for `splash+dflash2 (genie config)`, and `--profile uzu` for same-model `uzu` checkpoint pure-GPU PK). Run `python3 tools/bench/run.py --list-profiles` to print the full table.

## Measured Metrics

1. **Cold Prefill** (`512`, `2048` tokens): prefill throughput (`tok/s`) and TTFT (`ms`) with unique prompt salts per repetition.
2. **Steady-State Decode & DFlash2 Speedup** (`128` tokens): post-TTFT generation rate (`tok/s`), `DFlash2 Speedup` (`×`), TTFT delta (`ms`), and greedy output prefix.
3. **Cached TTFT & Multi-Turn Prefix Similarity** (`0%`–`80%` shared prefix, `1×` / `8×`): prefix reuse throughput and wall time with prefix caching enabled.
4. **Concurrent Aggregate Decode & Vision** (`2×` / `4×` / `8×`): aggregate `tok/s` and TTFT across simultaneous streaming clients (text and `1024×1024` multimodal images).
5. **AgentX Long-Horizon Coding Replay** (`128K`, `c = 2`, `T = 0.6`): TTFT p50/p90, ITL p50/p90, Per-User `tok/s`, Output `tok/s`, Cache Hit, and Requests (Err).
6. **Guardrails**: peak resident memory (`Peak RSS GiB`) and greedy prefix agreement against each model's `genie` baseline.

## Unit Tests

```sh
make test harness
```
