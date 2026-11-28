# Cross-Engine Benchmark Suite (`tools/bench`)

One-command local benchmark harness comparing **`genie`**, **`llama.cpp`**, **`mlx-lm`**, **`uzu`**, and **`splash`** — including **baseline vs `+dflash2` speculative decoding** and **multi-model comparisons** — on Apple Silicon. See [docs/bench.md](../../docs/bench.md) for full option details.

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
# Default run (qwen3.8-27b, baseline + DFlash2 across all 5 engines)
make bench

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

## Measured Metrics

1. **Cold Prefill** (`512`, `2048` tokens): prefill throughput (`tok/s`) and TTFT (`ms`) with unique prompt salts per repetition.
2. **Steady-State Decode & DFlash2 Speedup** (`128` tokens): post-TTFT generation rate (`tok/s`), `DFlash2 Speedup` (`×`), TTFT delta (`ms`), and greedy output prefix.
3. **Cached TTFT**: replay TTFT (`ms`) on a repeated prefix with prefix caching enabled.
4. **Concurrent Aggregate Decode** (`4` parallel requests): aggregate `tok/s` across simultaneous streaming clients.
5. **Guardrails**: peak resident memory (`Peak RSS GiB`) and greedy prefix agreement against each model's `genie` baseline.

## Unit Tests

```sh
make test harness
```
