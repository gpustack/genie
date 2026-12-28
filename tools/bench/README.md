# Cross-Engine Benchmark Suite (`tools/bench`)

One-command local benchmark harness comparing **`genie`**, **`inferrax`**, **`dllm.cpp`**, **`kapitsa`**, **`omlx`**, **`llama.cpp`**, **`mlx-lm`**, **`mlx-dspark`**, **`uzu`**, **`splash`**, and **`strata`** — including **baseline vs `+dflash2` / `+mtp` / native self-speculative decoding**, **multi-turn prefix reuse**, **multimodal vision**, and **AgentX long-horizon coding replay** — on Apple Silicon. See [docs/bench.md](../../docs/bench.md) for full option details and run [`./tools/bench/reproduce.sh`](./reproduce.sh) to reproduce every table and SVG row locally.

## Unified Cache Layout

All target models, DFlash2 drafters, engine checkouts/builds, and benchmark outputs live under `$BENCH_HOME` (default `~/.cache/genie-bench`):

```text
$BENCH_HOME/
├── models/
│   └── <model>/
│       ├── mlx/                    # Shared by genie, mlx-lm, and mlx-dspark (skipped if present)
│       ├── gguf/                   # Shared by llama.cpp, splash, and GGUF-only genie models (incl. split shards + root Engram PLE)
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
├── datasets/
│   └── <suite>/<filename>          # Commit-pinned, SHA-256-verified eval datasets
└── results/<timestamp>-<models>/
    ├── summary.md                  # Per-model tables, DFlash2 Summary, & paired eval tables
    ├── results.json                # Raw timings, eval items/metrics, engine SHAs, host metadata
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

# Time-bounded accuracy & anti-collapse evaluation (180s per suite, 90s drain)
python3 tools/bench/run.py \
  --models cyber-frost-35b \
  --engines genie \
  --suites seceval,humaneval,math500 \
  --eval-duration 180 \
  --eval-drain-timeout 90 \
  --eval-concurrency 4 \
  --eval-reasoning-effort high \
  --eval-seed 42

# NemoChonk-Nano-95B-A7B-Preview (`mistral_large5`): Genie vs Inferrax (`5bit-dynamic` / `8bit-dynamic` Q8/BF16 trunk; `inferrax` does not load `4bit-dynamic`'s Q6 trunk on GPU)
python3 tools/bench/run.py \
  --model nemochonk-nano-95b \
  --mlx-variant 5bit-dynamic \
  --engines genie,inferrax \
  --genie-spec-method mtp \
  --speculative-mode both \
  --inferrax-quant mxfp4 \
  --inferrax-kv-cache fp16 \
  --inferrax-expert-cache-mib 19456 \
  --inferrax-lookahead 3 \
  --suites prefill,decode,cached,concurrent,livecodebench,humaneval,seceval,mmmu-pro,ppl \
  --eval-reasoning-effort max \
  --eval-seed 42

# Clover-35B-A3B-Preview self-speculative vs AR + dllm.cpp Metal and 4-suite eval
python3 tools/bench/run.py \
  --model clover-35b-a3b \
  --mlx-variant 4bit-dynamic \
  --engines genie,dllm.cpp \
  --speculative-mode both \
  --clover-acceptance entropy \
  --clover-verify-experts 8 \
  --clover-penalties on \
  --suites prefill,decode,cached,concurrent,humaneval,math500,gpqa-diamond,zebralogic \
  --context 65536 \
  --eval-max-items 50 \
  --eval-max-tokens 12288 \
  --eval-temperature 0 \
  --eval-seed 42

# Clef-2 / SystemOne decision calibration, WorkflowEvals & extended perf
python3 tools/bench/run.py \
  --model clef-2 \
  --engines genie \
  --model-dir genie=/path/to/Clef-2-MLX-4bit-dynamic \
  --context 65536 \
  --max-images 32 \
  --systemone-image-counts 16,32 \
  --systemone-image-size 256x256 \
  --suites workflow-evals,typed-decisions,safeagents-judge,systemone \
  --eval-concurrency 4

# Cohere Transcribe 2.0 / Nano ASR accuracy, alignment, silence & RTFx perf
python3 tools/bench/run.py \
  --models cohere-transcribe-2.0-nano,cohere-transcribe-2.0 \
  --engines genie \
  --suites asr-samples,open-asr,fleurs,asr-silence,asr-perf \
  --eval-seed 42

# Muse-Glimmer-1.5-30B anti-collapse eval (coding, math, multimodal) + teacher-forced PPL
python3 tools/bench/run.py \
  --model muse-glimmer-1.5-30b \
  --engines genie \
  --suites humaneval,livecodebench,mmmu-pro,math500 \
  --eval-max-items 32 \
  --eval-reasoning-effort medium \
  --eval-seed 42
genie eval-ppl \
  --model-hf gpustack/Muse-Glimmer-1.5-30B-MLX-4bit-dynamic \
  --corpus /path/to/corpus.txt \
  --kv-format bf16

# Swift-Qwen4-35B-A3B vs stock Qwen4-35B-A3B cross-model paired eval (accuracy, token reduction, latency)
python3 tools/bench/run.py \
  --models swift-qwen4-35b-a3b,qwen4-35b-a3b \
  --engines genie \
  --suites livecodebench,humaneval,gpqa-diamond \
  --eval-reasoning-effort xhigh \
  --eval-concurrency 4 \
  --eval-seed 42

# Qwen3.8-Flash-Next (`qwen4exp` GGUF: primary 256E `qwen3.8-flash-next-coder-iq1m` or unpruned 512E `qwen3.8-flash-next-{iq3s,iq3xxs,iq2xs}` + split NVMe IQ4_NL PLE + root mmproj) AgentX c=2 131K vs llama.cpp (`-lm mmap --lazy-mode on --jinja`)
python3 tools/bench/run.py \
  --model qwen3.8-flash-next-coder-iq1m \
  --engines genie,llama.cpp \
  --speculative-mode off \
  --agentx \
  --agentx-duration 900 \
  --agentx-concurrency 2 \
  --align-concurrency \
  --skip-build \
  --no-update

# DeepSeek-V4.1-Flash-1214 (IQ1_M primary / IQ2_XXS secondary, 5 split shards + root Engram-IQ4_NL.gguf) AgentX c=2 131K vs llama.cpp
python3 tools/bench/run.py \
  --model deepseek-v4.1-flash-iq1m \
  --engines genie,llama.cpp \
  --speculative-mode off \
  --agentx \
  --agentx-duration 900 \
  --agentx-concurrency 2 \
  --align-concurrency \
  --skip-build \
  --no-update

# Dry-run planned build, download, and server commands
python3 tools/bench/run.py \
  --models qwen3.8-27b,qwen3.5-9b \
  --speculative-mode both \
  --dry-run
```

## Supported Suites & Dataset Sources

### Performance & Stress Suites (`--suites`)

| Suite | Workload & Scope | Source / Generation |
| --- | --- | --- |
| `prefill` | Cold prefill (`512`, `2048` tokens, greedy) | Deterministic synthetic prompts with unique per-rep salts |
| `decode` | Steady-state decode (`128` output tokens, greedy + DFlash2 speedup) | Deterministic synthetic prompts |
| `cached` | Prefix-cache hit TTFT (`0%`–`80%` shared prefix) | Deterministic shared-prefix prompt pairs |
| `concurrent` | Simultaneous streaming clients (`2×` / `4×` / `8×`) | Deterministic concurrent prompt batches |
| `multiturn` | Multi-turn prefix reuse (`1×` / `8×`) | Deterministic multi-turn dialogue traces |
| `vision` | Multimodal image prefill & decode (`1024×1024` inputs, VLM models) | Deterministic local PNG fixtures |
| `agentx` | Long-horizon coding replay (`128K`, `c = 2`, `--agentx` / `RUN_AGENTX=1`) | AIPerf trace replay (time-bounded via `--agentx-duration`) |
| `ppl` | Teacher-forced perplexity & mean NLL (`genie eval-ppl`) summary table | `--eval-ppl-corpus` file |
| `systemone` | Non-autoregressive decision latency (`p50`/`p95`/`mean`), question fan-out (`1`/`16`/`64`), prefix-cache speedup (`T > 1024`), long-context (`8k`/`16k`/`32k`) cold vs warm scaling, multi-image throughput (`--max-images`, `--systemone-image-counts`, `--systemone-image-size`), concurrent QPS (`1×`/`4×`/`8×`), & Peak RSS (`POST /v1/systemone`) | Deterministic structured JSON `state`, `questions`, & synthetic PNGs |

### Generic Accuracy & Anti-Collapse Eval Suites (`--suites`)

Eval datasets are downloaded on demand into `$BENCH_HOME/datasets/<suite>/` using **commit-pinned raw URLs** and verified against expected **SHA-256** checksums before grading (offline runs can pass `--eval-dataset-dir <dir>`):

| Suite | Domain & Grading | Items | Upstream Source (Pinned Commit) | SHA-256 (prefix) |
| --- | --- | ---: | --- | --- |
| `seceval` | Cybersecurity multi-choice (single & multi-select exact set match) | `2,000` | [`XuanwuAI/SecEval`](https://huggingface.co/datasets/XuanwuAI/SecEval/blob/205dab7b0888a06f4b53ca7d9c7093e1326683e1/questions.json) (`205dab7b`) | `194c3a51...` |
| `humaneval` | Python code generation (`pass@1` executed in a macOS `sandbox-exec` + `ulimit` subprocess with no network/writes/credential reads) | `164` | [`openai/human-eval`](https://github.com/openai/human-eval/blob/b9453e8f1865df0a0057a1383767caa400acfbcf/data/HumanEval.jsonl.gz) (`b9453e8f`) | `b796127e...` |
| `livecodebench` | Competitive programming (`pass@1`, stdin & functional tests inside macOS `sandbox-exec` + `ulimit` subprocess, no pickle) | configurable | [`livecodebench/code_generation_lite`](https://huggingface.co/datasets/livecodebench/code_generation_lite/blob/0fe84c3912ea0c4d4a78037083943e8f0c4dd505/test6.jsonl) (`0fe84c39`) | pinned |
| `mmmu-pro` | Multimodal vision-reasoning 10-option multiple choice (`A–J`, `image_url` data URLs, Parquet) | configurable | [`MMMU/MMMU_Pro`](https://huggingface.co/datasets/MMMU/MMMU_Pro/tree/0d7426df4ccb3d8704a992fe6850abee7c262127) (`0d7426df`) | pinned |
| `math500` | Competition math (`\boxed{...}` / symbolic & numeric equivalence) | `500` | [`HuggingFaceH4/MATH-500`](https://huggingface.co/datasets/HuggingFaceH4/MATH-500/blob/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl) (`6e4ed1a2`) | `35dc4108...` |
| `aime2024` | Olympiad integer math (AIME 2024 exact integer / LaTeX match) | `30` | [`QwenLM/Qwen2.5-Math`](https://github.com/QwenLM/Qwen2.5-Math/blob/a45202bd16f1ec06f433442dc1152d0074773465/evaluation/data/aime24/test.jsonl) (`a45202bd`) | `af2b8bd2...` |
| `aime2025` | Olympiad integer math (AIME 2025 exact integer / LaTeX match) | `30` | [`math-ai/aime25`](https://huggingface.co/datasets/math-ai/aime25/blob/563bb8404243c5f09de6ec262f2db674fe5bce9b/test.jsonl) (`563bb840`) | `b4e273c0...` |
| `gpqa-diamond` | Science multiple-choice (`\boxed{...}` / `Answer: <LETTER>`, Parquet) | Full Parquet | [`fingertap/GPQA-Diamond`](https://huggingface.co/datasets/fingertap/GPQA-Diamond/blob/68be7564497676e07a77a042fdb587deb88c51c3/test/gpqa_diamond.parquet) (`68be7564`) | `fdd6e951...` |
| `zebralogic` | Logic grid puzzles (`grid_mode` JSON/Markdown grid & cell-level exact match, Parquet) | Full Parquet | [`WildEval/ZebraLogic`](https://huggingface.co/datasets/WildEval/ZebraLogic/blob/0a473f5a0054835754ed156d5a79c6ce27178bb1/grid_mode/test-00000-of-00001.parquet) (`0a473f5a`) | `545cd5cc...` |
| `workflow-evals` | Batched `(case_id, node_id)` calibrated `noul` / `choice` / `score` accuracy (micro & macro), KL from gold, Brier, ECE, per-workflow breakdown, & NaN/Inf checks (`POST /v1/systemone`, zero-third-party-dep ZSTD `CODEC_ZSTD = 6` Parquet reader) | `705` cases / `1,372` nodes (`13,104` decisions) | `typesafeAI/evalsafe-invoice-processing` (`6beeb2d2`), `typesafeAI/evalsafe-customer-service` (`b1342f5a`), `typesafeAI/evalsafe-security-incidents` (`fbe1ea5c`), `typesafeAI/evalsafe-agent-trace-observability` (`86355409`) | `416db987...`, `06fdb2f4...`, `2de7a62c...`, `4faad8d1...` |
| `typed-decisions` | Calibrated `noul` / `choice` / `score` accuracy, KL from gold, Brier, ECE, per-workflow breakdown, & NaN/Inf checks (`POST /v1/systemone`, stdlib Parquet/Snappy reader) | `400` (`2,000` decisions) | [`LocalLLaMA/typed-decisions`](https://huggingface.co/datasets/LocalLLaMA/typed-decisions/blob/56e5fa72b1313a16c0b93eeda8ee101ea765583c/all/test-00000-of-00001.parquet) (`56e5fa72`) | `4f294f21...` |
| `safeagents-judge` | Tool-call safety judge: balanced accuracy, AUROC, false-block rate, category macro F1, & NaN/Inf checks (`POST /v1/systemone`, stdlib Parquet/Snappy reader) | `661` | [`harness-hub/safeagents-judge-bench`](https://huggingface.co/datasets/harness-hub/safeagents-judge-bench/blob/c71a3e14081d683b72fd332a32e9fa253fe96a48/data/test-00000-of-00001.parquet) (`c71a3e14`) | `bb09723e...` |
| `asr-samples` | Official ASR WER/CER, `10ms` & `80ms` word-timestamp boundary F1 (`20ms`/`50ms`), and forced alignment (`POST /v1/audio/{transcriptions,alignments}`) | `28` (14 languages) | `CohereLabs/cohere-transcribe-2.0[-nano]` `tests/samples.json` + `tests/audio/*.wav` | per-model manifest |
| `open-asr` | Public Open ASR Leaderboard subsets (`ami`, `earnings22`, `gigaspeech`, `spgispeech`, `urgent2024`, `voxpopuli`), seek-based row-group Parquet streaming stratified across shards | configurable | [`hf-audio/esb-datasets-test-only-sorted`](https://huggingface.co/datasets/hf-audio/esb-datasets-test-only-sorted/tree/de79e57adf9983993bcc72586d7313460825f5eb) (`de79e57a`) | commit-pinned |
| `fleurs` | 14-language multilingual WER (CER for `zh`, `ja`, `ko`) via explicit locale-to-ISO map (`ar_eg->ar`, `de_de->de`, `el_gr->el`, `en_us->en`, `es_419->es`, `fr_fr->fr`, `it_it->it`, `ja_jp->ja`, `ko_kr->ko`, `nl_nl->nl`, `pl_pl->pl`, `pt_br->pt`, `vi_vn->vi`, `cmn_hans_cn->zh`), row-group Parquet streaming | configurable | [`google/fleurs`](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd) (`70bb2e84`) | commit-pinned |
| `asr-silence` | Deterministic digital-silence and `-60 dBFS` noise clips (`1 s`, `5 s`, `15 s`, `30 s`) verifying non-speech hallucination rate `<= 1.0%` | `8` | Synthetic WAV generator (`asr_eval.py`) | deterministic |
| `asr-perf` | Short-form (`5 s`), long-form (`65 s`), `10ms`/`80ms` timestamped, forced-alignment, and concurrent (`c = 1, 4, 8`) latency `p50`, `RTFx`, and Peak RSS | synthetic | Synthetic WAV generator (`asr_eval.py`) | deterministic |

*(Parquet reader note: `bench/parquet_stdlib.py` supports `UNCOMPRESSED`, `SNAPPY`, and `ZSTD` (`CODEC_ZSTD = 6`) with zero required third-party dependencies — using Python 3.14+ `compression.zstd`, optional `zstandard`, `ctypes` `libzstd`, or the `zstd` CLI as fallbacks.)*

Key controls and guardrails for dataset eval suites:
- **Time-bounded execution**: `--eval-duration <sec>` stops dispatching new items when the budget expires (`0` runs the full dataset); `--eval-drain-timeout <sec>` bounds draining of in-flight requests and cancels stragglers cleanly. `--eval-max-items` caps shuffled item counts, and `--eval-seed` guarantees identical item ordering across arms.
- **Reasoning, token/latency & collapse diagnostics**: `--eval-reasoning-effort off|low|medium|high|xhigh|max` (`off` maps to wire `"none"`; `high`/`xhigh`/`max` auto-raise `--eval-max-tokens` to `32768`). Streaming separates `<think>` or `[THINK]` traces from final answers, records per-item `completion_tokens` and `reasoning_tokens` from SSE `usage` (omitting token metrics as `None` / `—` when `usage` is unavailable, and estimating `reasoning_tokens` proportionally from `usage.completion_tokens` when `reasoning_tokens` is omitted), `reasoning_chars`, `answer_chars`, and `latency_s` (plus mean/median suite aggregates `eval_<suite>_{mean,median}_{completion_tokens,reasoning_tokens,latency_s}` and `eval_<suite>_{agg,mean,median}_tok_s`), and tracks `repetition_collapse_count`, `truncated_thinking_count`, and `empty_answer_count`.
- **Paired intersection & cross-model reporting**: When multiple arms or checkpoints run under a time budget, `summary.md` and `results.json` report per-model paired accuracy deltas (`Delta pp`, plus paired token/latency deltas when available) and additive cross-model comparisons (`eval_cross_model_paired_comparisons` across models sharing `(suite, engine, variant)`, e.g. `swift-qwen4-35b-a3b` vs `qwen4-35b-a3b`) strictly over the exact `item_id` intersection completed by both arms.

## Sampling & Config Alignment

- **8K suites (`prefill`, `decode`, `cached`, `concurrent`, `multiturn`, `vision`)**: every request sends `"temperature": 0.0` (greedy argmax), verified by lossless `Greedy Match` against each model's `genie` baseline.
- **AgentX (`--agentx`, `128K` / `131K`, `c = 2`)**: `reproduce.sh` passes identical stochastic sampling parameters (`--agentx-temperature 0.6 --agentx-top-p 0.95 --agentx-top-k 20 --agentx-seed 42`, forwarded as `--extra-inputs '{"temperature":0.6,"top_p":0.95,"top_k":20,"seed":42}'` alongside AIPerf's `ignore_eos=true` and `--random-seed 42`) and aligned server concurrency (`--align-concurrency --concurrency 2`) to every engine. For GGUF-only multi-shard models, `tools/bench` resolves all split shards plus shared root PLE/Engram and `mmproj` files (preserving HF Hub snapshot `.gguf` symlink filenames on `--model-dir` overrides by canonicalizing only the parent directory): `qwen3.8-flash-next-coder-iq1m` (primary 256E `IQ1_M` + split NVMe `IQ4_NL` PLE + root `mmproj-Qwen3.8-Flash-Next-BF16.gguf`) and unpruned 512E siblings `qwen3.8-flash-next-{iq3s,iq3xxs,iq2xs}` launch `genie serve --model <shard-1.gguf>` against `llama-server -m <shard-1.gguf> -lm mmap --lazy-mode on --jinja`; `deepseek-v4.1-flash-{iq1m,iq2xxs}` launch `genie serve --model <shard-1.gguf> --ple <engram.gguf>` against `llama-server -m <shard-1.gguf> --ple <engram.gguf> --lazy-mode auto`.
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
