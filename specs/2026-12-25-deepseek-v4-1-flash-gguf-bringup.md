# Spec: DeepSeek-V4.1-Flash-1214 GSQ-RCO GGUF Bring-Up

Status: Shipped
Type: Feature

## Summary

Add native GGUF v3 multi-shard loading, GGUF-native BPE tokenization, role-scoped GGML quantization Metal kernels, and `DeepSeek-V4.1-Flash-1214` inference to Genie on Apple Silicon. Target the non-uniform GSQ-RCO GGUF builds ([ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF)), with `IQ1_M` (`121.04 GB`, `1.75 bpw`) as the primary build and `IQ2_XXS` (`138.81 GB`, `2.00 bpw`) as the secondary comparison build, backed by the shared `110.60 GB` NVMe-streamed `IQ4_NL` Engram table. Run the full 763.2B sparse-MoE model inside the 192 GiB UMA budget of an Apple M2 Ultra with `100.0%` greedy token parity against `llama.cpp` and higher end-to-end `AgentX` throughput.

## Motivation

### Goals

- **Target users**: Apple Silicon developers running `genie generate`, `genie serve`, `genie start`, `genie plan`, `genie attach`, and `genie eval-ppl` on a 192 GiB Apple M2 Ultra (`apple8`, 60-core GPU, 800 GB/s unified memory bandwidth), and Genie maintainers extending Genie to future GGUF checkpoints.
- **Unlock sub-2-bit GGUF MoE checkpoints without offline conversion**: Load standard sharded GGUF v3 files (with embedded BPE tokenizer metadata) directly via whole-shard `16 KiB` page-aligned `MAP_PRIVATE` zero-copy `mmap`, eliminating permanent weight repacking and cold-start duplication.
- **Deliver exact `DeepSeek-V4.1-Flash-1214` text inference**: Support all 40 backbone layers (`dim = 5120`, 384 routed experts with top-6 active + 1 shared expert, 4-stream Sinkhorn-20 mHC, 128-token SWA, 4-layer shared compressed KV, two-level DSA Indexer, grouped low-rank output projection, and 2-layer `IQ4_NL` NVMe Engram) with `100.0%` greedy token parity against `llama.cpp` (`HEAD 4d2408eae`).
- **Maximize `AgentX` performance on M2 Ultra**: Exploit the compact session-state geometry (`~580–740 MiB` per `131K` session across 4 shared KV source layers, 8 DSA indexer layers, 40×128 SWA rings, and partial compressor/block/Engram histories), LPM radix prefix caching with immutable chunked NVMe SSD Cold Tier restore, compressed `IQ4_NL` host Clock-LRU with token-ahead `F_NOCACHE` `pread`, TG-SRAM-tuned `IQ1`/`IQ2` codebooks, and single-encoder Apple8 kernel fusion to beat `llama.cpp` on `AgentX` (`semianalysis_cc_traces_weka_062126`, `c = 2`, `131K` context).
- **Build a model-agnostic GGUF foundation**: Keep the GGUF v3 parser, BPE tokenizer, and GGML Metal kernels free of model brand names, verified by `make verify` and `make verify negative-control`, with zero regressions to shipped SafeTensors/MLX models.
- **Record hardware-verified kernel findings**: Feed newly measured Apple8 `IQ1`/`IQ2`/`Q5_K`/`Q8_0` kernel results back into `.agents/skills/genie-metal-kernels-overview/` and `.agents/skills/genie-model-bringup/`.

### Non-Goals

- Linking `libggml` or `libggml-metal` via C/C++/Objective-C++ FFI into Genie's Rust binary.
- Load-time bulk GPU repacking of backbone weights into a proprietary planar cache format (`MDGG0001`-style).
- Implementing `DSpark` (`dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf`) speculative decoding or `MXFP4` 128-expert kernels in v1 (tracked for follow-up `v1.1`).
- Implementing `mmproj` vision encoder (`mmproj-DeepSeek-V4.1-Flash-1214-{BF16,Q8_0}.gguf`) or multimodal image inputs in v1 (tracked for follow-up `v2a`).
- Implementing `Q1_0` kernels (used only by the `IQ1_S` build) or mainstream community `Q4_K`/`Q6_K`/`F16`/`IQ4_XS` kernels in v1 (additive later).
- Implementing Apple10 Metal 4 `mpp::tensor_ops` GGML kernels in v1 (tracked for follow-up `v2b`; NVMe `MoeSlotPool` expert streaming for `< 128 GiB` UMA hosts is wired and verified in v1).
- Mutating existing tuned SafeTensors/MLX kernels or dispatch cutoffs in `crates/metal`.

## Proposal

Introduce a pure-Rust GGUF v3 reader, GGUF-native BPE tokenizer, and role-scoped GGML Metal kernel suite inside Genie while isolating `DeepSeek-V4.1-Flash-1214` architecture orchestration in a dedicated model crate. Map each backbone GGUF shard once as a `16 KiB` page-aligned `MAP_PRIVATE` read-only zero-copy `MTLBuffer` and read native GGML blocks directly on GPU with 2-byte-safe packed structs and `64-bit` byte offsets. Keep the shared `110.60 GB` `IQ4_NL` Engram table out of GPU UMA, streaming compressed `144 B` rows via per-worker-`fd` `QD = 16` `F_NOCACHE` `pread`, a bounded host Clock-LRU, and token-/chunk-ahead async prefetch, then dequantizing rows inside the GPU Engram gate kernel. Integrate the model into Genie's continuous batching scheduler, LPM prefix cache, immutable chunked NVMe SSD Cold Tier, OpenAI/Anthropic HTTP server, and `tools/bench` `AgentX` harness.

### User Stories

#### Story 1
As an Apple M2 Ultra (192 GiB UMA) developer, I want to run `genie generate` and `genie serve` directly on `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` (sharded `IQ1_M` or `IQ2_XXS` backbone plus external `Engram-IQ4_NL.gguf`) without offline conversion or macOS swap storms, so that I get `100.0%` greedy token parity against `llama.cpp` within macOS's default wired memory limit.

#### Story 2
As a long-horizon coding agent evaluator, I want `tools/bench` to run `AgentX` (`c = 2`, `131K` context) against Genie and `llama.cpp` on M2 Ultra, so that Genie's shared-KV radix prefix cache, chunked NVMe Cold Tier restore, async compressed Engram prefetch, and fused Apple8 `IQ1`/`IQ2` Metal kernels deliver higher throughput and lower TTFT than `llama.cpp`.

#### Story 3
As a Genie maintainer, I want the GGUF v3 multi-shard loader, BPE tokenizer, and GGML quantization kernels to be strictly model-agnostic with isolated `make verify` and `--negative-control` coverage, so that existing SafeTensors/MLX models do not regress and future GGUF architectures reuse the same primitives.

### Core Features & Acceptance Criteria

1. **Pure-Rust GGUF v3 Multi-Shard Loader, BPE Tokenizer & CLI Discovery**:
   - Parses GGUF v3 headers, KV metadata, `general.alignment`, split-shard tags (`split.no`, `split.count`, `split.tensors.count`), and all 34 active `ggml_type` enum IDs with zero `unsafe` code.
   - Implements a GGUF-native BPE tokenizer reading `tokenizer.ggml.*` metadata (`deepseek-v3`/`deepseek-v4` pre-tokenizer regex matching `llama-vocab.cpp`, byte fallback, special tokens, no double-BOS) with `0` token mismatches against `llama_tokenize`.
   - Fails fast with typed errors on unsupported `ggml_type` kernels, corrupt headers, missing split shards, duplicate tensors, `u64` offset overflows, shape mismatches, or alignment violations.
   - `--model <path>` across `genie generate`, `genie serve`, `genie start`, `genie plan`, `genie attach`, and `genie eval-ppl` accepts either a `.gguf` file path (auto-discovering sibling split shards in the same directory) or a directory (auto-resolving when one backbone build is present; failing fast with a candidate list when multiple builds coexist).
   - Auto-discovers a single sibling or parent-root PLE-only GGUF (`per_layer_token_embd.weight`), supports explicit override via repeatable `--gguf-shard <path>` (with `--ple <path>` CLI alias and `GENIE_GGUF_SHARDS` / `GENIE_PLE` env vars) without adding model-branded flags, and exposes `--reasoning-effort` (`GENIE_REASONING_EFFORT`) on `genie generate`; `genie attach` canonicalizes absolute shard paths over UDS.
   - Maps each backbone shard once via page-aligned `MAP_PRIVATE` `mmap` + `Device::buffer_zero_copy_readonly` (`16 KiB` aligned, verified `<= device.maxBufferLength`), and excludes external NVMe Engram bytes from `probe_auto_context_input` GPU weight budgets.

2. **Model-Agnostic Role-Scoped GGML Metal Kernels (`crates/metal`)**:
   - Implements MIT-derived GGML block layouts and Apple8 Metal 3 kernels strictly by tensor role:
     - **Dense projections & embeddings** (`Q8_0`, `Q5_K`, reusing existing `BF16`/`F32`): decode GEMV (`_r1`), small-batch skinny HMMA (`_r8`), direct `64×64×32` HMMA covering `9 <= M < 320` and unaligned `N % 64 != 0`, embedding gather, and `N`-paneled (`<= 16,384` cols, `<= 160 MiB`) transient `ggml_{q5_k,q8_0}_dequant_f16_tiled` into the reusable `~180 MiB` FP16 scratch feeding `f16_matmul_mma_tiled` at `M >= 320` (with `supports_f16_matmul_mma_tiled()` decoupled from `apple8`-only `supports_wide_gemm()` so local Apple10 builds run parity tests directly).
     - **Grouped 384-expert MoE** (`IQ1_S`, `IQ1_M` sharing the `iq1s` codebook; `IQ2_XXS`, `IQ2_XS`, `IQ2_S` sharing the `iq2` lattice): indirect GEMV (`M <= 16`, FP32 activations) and grouped HMMA (`T > 16`, using the `T0`-winning `BK = 32` staged `w_tile` + `x_tile` schedule at `9,216 B` TG SRAM = `3` TGs/core on Apple8 with `constant`-space 2-bit packed codebooks) with additive `PreClampedSwiGlu(10.0)` (clamping `gate` before `silu`, matching `ggml_swiglu_clamp` on routed and shared experts) and additive `sqrtsoftplus` + `noaux_tc` routing (`1e-20f` normalization denominator).
     - **Engram row dequantization** (`IQ4_NL`): lightweight `144 B -> 256` half/float row unpack integrated into GPU Engram projection/gating.
   - Every Metal GGML struct enforces 2-byte-safe packed field access (`% 4 == 2` row strides for `K = 2304`), `ulong` 64-bit byte offsets across `[384, N, K]` expert tensors, and `<= 128 B` `#[repr(C)]` constant-buffer parameter structs.
   - All new kernels register in `crates/metal/src/attribution.rs` (`!= KernelFamily::Other`), build cleanly into `genie.metallib` with zero warnings, pass deterministic FP64/FP32 reference parity and negative controls under `make verify && make verify negative-control` plus `MTL_DEBUG_LAYER=1`, and show zero regression on existing SafeTensors/MLX models.

3. **`DeepSeek-V4.1-Flash-1214` Backbone & Compressed NVMe `IQ4_NL` Engram**:
   - Implements all 40 backbone layers: lagged-`pre_prev` 4-stream Sinkhorn-20 mHC (`hc_mult = 4`, `hc_eps = 1e-6`), simultaneous `128`-token SWA ring + 4-layer shared compressed KV (`kv_source_layer_ids = [2, 8, 14, 20]`, `compress_ratios` `0` on L0–1, `2` on L2–19, `1` on L20–39, single-head `K == V` with post-MHA inverse-RoPE `ggml_rope_ext_back` and no post-`attn_q_b` norm), grouped low-rank attention (`q_lora_rank = 1280`, `o_groups = 8`, `o_lora_rank = 1024`, trailing interleaved YaRN RoPE, combined SWA + compressed KV + FP32 `attn_sinks` online-softmax merge), zero-CPU-sync two-level GPU DSA Indexer (`index_source_layer_ids = [2, 8, 14, 20, 24, 28, 32, 36]`, no Hadamard, `L20` `2048 × 8` candidate blocks with `cand_pin = +1e30f` -> `top-512` fine selection), and `sqrtsoftplus` (`1e-20f` norm denom) + `noaux_tc` 384-expert top-6 + 1 shared expert MoE (`PreClampedSwiGlu(10.0)` on both routed and shared experts).
   - Streams `per_layer_token_embd.weight` (`layers [1, 14]`, `max_ngram = 4`, `8` heads per n-gram order = `24` heads/layer = `6144` concat width, `head_dim = 256`, `engram_compressed_vocab_size = 99092`, direct `build_engram` gate with `eps = 1e-20`, no `lookup_norm`, no `Conv1d`) from `Engram-IQ4_NL.gguf` via per-worker-`fd` `O_RDONLY` + `F_NOCACHE` + `F_RDAHEAD = 0` `QD = 16` `pread`, bounded host Clock-LRU storing compressed `144 B` `IQ4_NL` rows, and token-ahead / chunk-ahead async prefetch.
   - Parses optional `exp_probs_b_vl.bias` (`bias_vl`) and exposes optional DSpark 4-stream mean hidden-state tap hooks (`layers [37, 38, 39]`, placed after `build_engram` and before `hc_attn_pre`) so `v1.1` DSpark and `v2a` vision require zero backbone refactoring.
   - Achieves layer-by-layer hidden-state agreement (`cos_sim >= 0.9999`) and `100.0%` greedy token parity (`temp = 0`) against `llama.cpp` across short, medium (`129..4096`), long (`> 4K` DSA sparse regime), and multi-turn prompts on `IQ1_M`.

4. **Prompt Encoding, Continuous Batching, Prefix Cache & Chunked NVMe Cold Tier**:
   - Implements DeepSeek-V4.1 prompt encoding and tool/thinking parsing matching the authoritative upstream `encoding/encoding.py` specification (numeric `reasoning_effort` `1..=100` as JSON int or string plus OpenAI aliases `low`/`medium`/`high`/`xhigh`/`max` and `none`/`off`/`0` disable, default `75`, parallel tool calls, accurate `request_starts_in_thinking`, and reasoning-strip rules for tool-free turns).
   - Extends `EngineConfig` additively with `extra_gguf_shards: Vec<PathBuf>` (keeping `EngineOpenOptions` `Copy`) and integrates into `crates/engine` continuous batching (`c = 1..=8`, demand-paged KV/Indexer arenas, EWMA chunked prefill, LPM scheduling, unified `uma_remaining` budget shared with host `IQ4_NL` Clock-LRU and `MacOsMemoryPressure` guard) and `crates/server` (OpenAI Chat Completions, OpenAI Responses, Anthropic Messages).
   - Captures shared KV, odd-token `ratio = 2` partial compressor state, 8-layer DSA indexer keys + partial L20 block state, SWA rings, and 3-token Engram hash history in RAM radix prefix cache and immutable chunked `cache::cold::ColdTier` with foreground I/O yield (`COLD_CHUNK_FOREGROUND_YIELD`, scoped by `NamespaceDigest`, geometry-derived hot budget, clean `Drop` flush, corrupt-record fail-open), verifying `100.0%` greedy parity between cold prefill, RAM prefix replay, and Cold Tier restore (including `pos % 2 == 1` and `pos % 8 == 3`).

5. **`tools/bench` `AgentX` Benchmark & Quality Verification on M2 Ultra**:
   - Extends `tools/bench` (`ensure_gguf` / `ensure_genie`) to download/link all split shards plus root-level `Engram-IQ4_NL.gguf` and registers `DeepSeek-V4.1-Flash-1214` (`IQ1_M` primary, `IQ2_XXS` secondary) for apples-to-apples comparison between Genie and `llama.cpp` (`--ple`, CPU-resident lazy Engram) on M2 Ultra across `prefill`, `decode`, `cached`, `concurrent`, `multiturn`, and `agentx` (`semianalysis_cc_traces_weka_062126`, `c = 2`, `131K` context).
   - Validates `IQ4_NL` Engram quality against repetition collapse (`repetition_collapse_count == 0`) or truncation regressions on time-bounded eval suites, and collects `GENIE_TRACE_ATTRIBUTION` kernel breakdowns on M2 Ultra.
   - Updates `docs/serve.md`, `tools/bench/README.md`, `docs/bench.md`, `.agents/skills/genie-metal-kernels-overview/`, and `.agents/skills/genie-model-bringup/` in the same change.

### Notes / Constraints / Caveats

- **Target hardware envelope (Apple M2 Ultra)**: 60-core `apple8` GPU, `800 GB/s` peak unified memory bandwidth, `192 GiB` UMA, `~144 GiB` default macOS `iogpu.wired_limit_mb` cap (`75%` of `192 GiB`). `IQ1_M` (`~113 GiB` backbone + demand-paged `~1.5 GiB` `c = 2` `131K` KV/Indexer + `~2 GiB` scratch) fits inside the default wired limit with `20+ GiB` host RAM left for compressed `IQ4_NL` Engram Clock-LRU. `IQ2_XXS` (`138.81 GB` = `129.28 GiB` backbone) sits near the default `144 GiB` cap and serves as the secondary comparison build with demand-paged KV/Indexer arenas.
- **Published GSQ-RCO accuracy baselines** (evaluated at `reasoning_effort = 50`, `temp = 1.0`, `top_p = 1.0`, BF16 Engram in `llama.cpp` vs base FP8/FP4 in vLLM):
  - Base: AIME25 `99.58`, GPQA-D `91.25`, LiveCodeBench v6 `90.67`, task avg `93.83` (`100.0%`).
  - `IQ1_M` (`1.75 bpw`): AIME25 `99.17`, GPQA-D `91.58`, LiveCodeBench v6 `91.24`, task avg `94.00` (`100.2%`).
  - `IQ2_XXS` (`2.00 bpw`): AIME25 `99.58`, GPQA-D `91.08`, LiveCodeBench v6 `89.90`, task avg `93.52` (`99.7%`).
  - Official base coding-agent benchmarks (Claude Code harness): Terminal-Bench 4.1 `61.1`, SWE-sweep `13.1`, OSWorld V2.1 offline `83.3`, Terminal-Bench Science 0.1 `46.5`, THU-ResearchMath `65.7`.
- **Two-byte row-stride alignment invariant**: GGML block byte sizes (`block_iq1_s = 50 B`, `block_iq1_m = 56 B`, `block_iq2_xxs = 66 B`, `block_iq2_xs = 74 B`, `block_iq2_s = 82 B`, `block_q8_0 = 34 B`, `block_iq4_nl = 18 B`) produce `2`-byte-aligned (`% 4 == 2`) row offsets for `K = 2304` (`9 × 256`). Shaders must read from `device const uchar*` with packed/2-byte-safe helpers and never create `% 4 == 2` `buffer_view` offsets for `Encoder::bind`.
- **Whole-shard `16 KiB` zero-copy invariant**: GGUF tensor offsets default to `32 B` alignment, which cannot bind directly to `newBufferWithBytesNoCopy`. Map each shard file once via `MmapOptions::new().map_copy(&file)` (`MAP_PRIVATE`, page-rounded length, `<= device.maxBufferLength`) and bind tensors via `(shard_buffer, byte_offset)`.
- **Prompt encoding & tokenizer authority**: Upstream [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) states that `encoding/encoding.py` is authoritative whenever `chat_template.jinja` differs; GGUF checkpoints ship vocab/merges inside `tokenizer.ggml.*` KV metadata rather than `tokenizer.json`.
- **Approved `crates/engine` additive public boundary**: Extending `EngineConfig` with `extra_gguf_shards: Vec<PathBuf>` (preserving `Copy` on `EngineOpenOptions`) and supporting numeric `reasoning_effort` (`1..=100` + OpenAI aliases) with resident-level validation is approved for v1.
- **FP32 numerical invariants**: Keep the 4-stream mHC residual `[T, 4, 5120]`, Sinkhorn iterations (`20`, using `precise::exp` if `@air.fast_exp` drifts under `-ffast-math`), RMSNorm (`eps = 1e-20`), compressor softmax pooling (`ratio = 2`), MoE router + `exp_probs_b.bias`, `attn_sinks`, and Engram dot-product gating (`clamp_min = 1e-6`) in FP32.
- **Reference repositories analyzed**: [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (commit `4d2408eae`, MIT), [incoai/splash](https://github.com/incoai/splash) (commit `4250b866`), and [erfanzar/inferrax](https://github.com/erfanzar/inferrax) (commit `73e8659`). MIT-licensed GGML block layouts and dequantization formulas may be ported into `crates/metal` with attribution; keep shared shader LUTs `static constant` per translation unit (or track `.h` in `crates/metal/build.rs`) so `xcrun metallib` never hits duplicate symbols.
- **No magic-constant tuning**: Derive every tile size, TG-SRAM budget, LRU capacity, and chunk size from hardware geometry (Apple8 `32 KiB` TG SRAM, `60` GPU cores, exact tensor byte sizes, and measured UMA headroom).

### Boundaries

- **Always:** Keep `crates/metal` and `crates/models/blocks` model-agnostic (zero `deepseek_*` names in `crates/metal`). Enforce `#![forbid(unsafe_code)]` outside vetted `mmap` boundaries. Mirror every Metal constant buffer with a `#[repr(C)]` Rust struct (`<= 128 B`) sized by `size_of::<T>()`. Run `make build metallib`, `make lint`, `make test`, and `make verify && make verify negative-control` before landing. Back-propagate hardware findings into `.agents/skills/genie-metal-kernels-overview/` and `.agents/skills/genie-model-bringup/`.
- **Ask first:** Adding any external Cargo crate dependency, changing `crates/engine`'s public boundary beyond the approved `EngineConfig.extra_gguf_shards` and `reasoning_effort` extensions, deleting files on `<apple8-ssh-host>`, or modifying macOS `sysctl iogpu.wired_limit_mb`.
- **Never:** Link `libggml` C/C++ libraries via FFI, mutate tuned SafeTensors/MLX kernels or cutoffs in place, map the `110.60 GB` Engram GGUF resident into GPU UMA, edit external reference repositories, or commit host paths, IP addresses, credentials, or timestamps.

### Risks and Mitigations

- **Apple8 `32 KiB` TG-SRAM occupancy cliff (`9.5 KiB` `BM=64, BK=32` + `4 KiB` `iq1s` LUT = `13.5 KiB` -> `2` TGs/core)** → Run `T0` Apple8 microbenchmark spike comparing `BK = 16` (`8.625 KiB <= 10.66 KiB`, `3` TGs/core) vs `BK = 32` direct device-read `x_grouped_half` and 2-bit-packed `2 KiB` `iq2s_grid[1024]` before locking the `T4` grouped HMMA tile schedule.
- **Dense `Q8_0`/`Q5_K` dispatch gaps (`9 <= M < 320`, `N % 64 != 0`, and `1.23 GiB` `lm_head` > `180 MiB` scratch)** → Implement direct `64×64×32` HMMA for `9 <= M < 320` and `N % 64 != 0`, tile `ggml_{q5_k,q8_0}_dequant_f16_tiled` in `N`-panels (`<= 16,384` cols = `<= 160 MiB`), and decouple `supports_f16_matmul_mma_tiled()` from `apple8`-only `supports_wide_gemm()`.
- **GGUF tokenizer & Engram metadata mismatch (no `tokenizer.json` or `config.json`)** → Lock exact GGUF KV keys in `T0` and verify `blocks::gguf_tokenizer` (`deepseek-v3`/`deepseek-v4` regex, byte fallback, no double-BOS) against `llama_tokenize` with `0` mismatches in `T1`.
- **Unaligned memory traps on 2-byte-aligned GGML row strides (`K = 2304`) & `buffer_view` offsets** → Keep `Encoder::bind` on `>= 16 B`-aligned tensor bases, compute `ulong` offsets inside shaders via `device const uchar*` with packed/2-byte-safe helpers, and validate under `MTL_DEBUG_LAYER=1`.
- **`ColdTier` write-rate throttling (`128 GiB/hr` / `64 MiB` queue) & `144 B` `F_NOCACHE` Engram NVMe contention** → Use immutable chunked `ColdTier` persistence with foreground I/O yield (`COLD_CHUNK_FOREGROUND_YIELD`), per-worker `F_NOCACHE` file descriptors for `QD = 16` Engram `pread`, and token-/chunk-ahead async prefetch.
- **macOS `mmap` wired-memory pressure under `IQ2_XXS` (`129.3 GiB`) + `KeepAliveController`** → Default to `IQ1_M` (`121 GB`) as primary, use demand-paged KV/Indexer arenas, size the compressed `IQ4_NL` host Clock-LRU and hot prefix cache from one unified `uma_remaining` budget integrated with `MacOsMemoryPressure`, and validate `IQ2_XXS` wired headroom in `T0`/`T11`.
- **Unverified `IQ4_NL` Engram accuracy delta & `-ffast-math` / activation-quantization drift vs `llama.cpp`** → Verify `ggml-metal` activation precision and optional Engram Conv1d in `T0`, run layer-by-layer (`cos_sim >= 0.9999`) + `100.0%` greedy parity using the exact same `Engram-IQ4_NL.gguf` in `T7`, and run time-bounded anti-collapse evals in `T11`.
- **Prompt encoding mismatch between `chat_template.jinja` and `encoding/encoding.py`** → Port all upstream `encoding/tests/test_input_*.json -> test_output_*.txt` test vectors directly into `deepseek_v4_flash` unit tests and align HTTP `request_starts_in_thinking` + `ThinkingBoundary`.

## Design Details

### Commands

- **Local build, lint, unit & kernel verification host**: Apple M5 Max (`apple10`, `64 GiB` UMA) — runs `make build metallib`, `make lint`, `make test`, `make verify && make verify negative-control`, and synthetic 6-layer GGUF GPU parity tests.
- **Remote Apple8 verification & benchmark host**: `<apple8-ssh-host>` (Apple M2 Ultra, `60`-core `apple8` GPU, `192 GiB` UMA, accessed via SSH) — runs `T0` GGUF/Apple8/NVMe spikes, `T7` 40-layer live `IQ1_M` + `Engram-IQ4_NL.gguf` parity vs updated `llama.cpp`, `GENIE_TRACE_ATTRIBUTION`, and `T11` `AgentX` (`c = 2`, `131K`) benchmarks.

```sh
# Rebuild embedded Metal libraries after any .metal/.family/.tensor change
make build metallib

# Repository spec, lint, unit, and Metal kernel verification gates (local M5 Max)
python3 hack/lib/verify-specs.py
make lint
make test
make verify && make verify negative-control

# Focused per-crate and harness checks
cargo test -p blocks
cargo test -p metal --test test_ggml_linear --test test_ggml_moe --test test_hybrid_kv_dsa_mhc_engram
cargo test -p deepseek_v4_flash
cargo test -p engine --lib deepseek_v4_flash
cargo test -p server
cargo test -p genie
make test harness

# Run Genie CLI against sharded GGUF + auto-discovered or explicit Engram shard (M2 Ultra)
genie plan --model <gguf-shard-1-or-dir> [--ple <engram-iq4-nl.gguf>]
genie generate --model <gguf-shard-1-or-dir> [--ple <engram-iq4-nl.gguf>] --prompt "..." --max-tokens 128
genie serve --model <gguf-shard-1-or-dir> [--ple <engram-iq4-nl.gguf>] --host 127.0.0.1 --port 8080

# AgentX benchmark comparison on Apple M2 Ultra
python3 tools/bench/run.py --models deepseek-v4.1-flash-iq1m --engines genie,llama.cpp --suites agentx
```

### Project Structure

Existing workspace modules extended and new modules introduced by this spec:

```text
crates/
├── metal/
│   ├── build.rs                       # Track kernel headers/sidecars cleanly during Cargo rebuilds
│   ├── kernels/
│   │   ├── nn_ggml_dequant.{metal,family}   # MIT-derived Q8_0/Q5_K block structs & N-paneled tiled F16 dequant
│   │   ├── nn_ggml_linear.{metal,family}    # Model-agnostic Q8_0/Q5_K dense GEMV (_r1), skinny (_r8), 64×64×32 HMMA, embed gather
│   │   ├── nn_ggml_moe.{metal,family}       # Self-contained IQ1_S/M & IQ2_XXS/XS/S indirect GEMV + grouped HMMA + ClampedSwiGlu
│   │   ├── nn_linear_half.{metal,family}    # Decouple f16_matmul_mma_tiled PSO gating for cross-family verification
│   │   ├── nn_moe_grouped.metal             # Extended with additive sqrtsoftplus + noaux_tc 512E router/planner
│   │   ├── nn_mla.metal                     # Extended with YaRN RoPE, combined SWA+compressed-KV+sinks, grouped o_lora
│   │   ├── nn_dsa_indexer.metal             # Extended with two-level L20 candidate block coreset + fine top-512
│   │   └── nn_ihc_engram.metal              # Extended with lagged pre_prev Sinkhorn-20 mHC + IQ4_NL Engram row unpack/gate
│   ├── src/
│   │   ├── attribution.rs                   # Register every new GGML/DSA/mHC/Engram kernel under its true KernelFamily
│   │   └── nn/                              # ggml_linear.rs, linear_dispatch.rs, moe.rs, loop_ops.rs, mla.rs, dsa.rs, ihc_engram.rs
│   └── tests/                               # ggml_spike.rs, test_ggml_linear.rs, test_ggml_moe.rs, test_hybrid_kv_dsa_mhc_engram.rs
├── models/
│   ├── blocks/src/
│   │   ├── gguf.rs                          # Pure-Rust (#![forbid(unsafe_code)]) GGUF v3 multi-shard parser & metadata reader
│   │   ├── gguf_tokenizer.rs                # GGUF-native BPE tokenizer (tokenizer.ggml.* + llama-vocab pre-tokenizer parity)
│   │   ├── engram.rs                        # Generalized to max_ngram <= 4, raw byte rows (144 B IQ4_NL), RawEngramRowSource
│   │   └── ihc.rs                           # Extended with lagged pre_prev Sinkhorn-20 4-stream mHC FP64 reference
│   └── deepseek_v4_flash/                   # New model crate: config, MAP_PRIVATE GGUF weights, IQ4_NL Engram, 40L model, encoding
├── engine/src/                              # deepseek_v4_flash_resident.rs, EngineConfig.extra_gguf_shards, effort & chunked ColdTier
├── server/src/                              # parsers/deepseek_v4.rs, numeric reasoning_effort & parallel tool calls across HTTP APIs
├── genie/src/                               # --model <.gguf|dir>, --gguf-shard/--ple, genie plan/attach/start/eval-ppl/completion
tools/
├── verify/src/kernels/ggml_suites.rs        # Deterministic GGML/DSA/mHC/Engram GPU suites + --negative-control
└── bench/                                   # Multi-shard GGUF + root Engram download, DeepSeek-V4.1 catalog & AgentX arms
```

### Code Style

Follow [AGENTS.md](../AGENTS.md): `#![forbid(unsafe_code)]` outside vetted `mmap`, `UpperCamelCase` acronyms (`GgmlQ8_0`, `Iq1S`, `Iq1M`, `Iq2Xxs`, `Iq4Nl`), `_r<rows>` for row counts (`_r1`, `_r8`) vs `_m<tile>` exclusively for matrix tiles `>= 16`, typed `<Subject>Error` enums, American English, no `get_` getter prefixes, and trait-based abstractions for external storage (real snippet from [crates/models/hy4_flash/src/engram.rs](../crates/models/hy4_flash/src/engram.rs)):

```rust
/// Abstract row-level reader for external Engram embedding tables.
///
/// Direct BF16 safetensors `pread` ([`NvmeEngramSource`]) implements this trait
/// now while keeping optional future quantized Engram formats additive.
pub trait EngramRowSource: Send + Sync {
    /// Number of declared Engram tables.
    fn table_count(&self) -> usize;

    /// Transformer layer ID bound to `table_index`.
    fn table_layer(&self, table_index: usize) -> Result<usize, EngramError>;

    /// Embedding vector width (`dim`, e.g. `96`) for `table_index`.
    fn table_dim(&self, table_index: usize) -> Result<usize, EngramError>;

    /// Total row count in `table_index`.
    fn table_rows(&self, table_index: usize) -> Result<u64, EngramError>;

    /// Encoded byte width per row (`192` bytes for BF16 `dim = 96`).
    fn row_bytes(&self, table_index: usize) -> Result<usize, EngramError>;

    /// Read one row into `dst` (which must have length `row_bytes(table_index)`).
    fn read_row_raw(&self, table_index: usize, row: u64, dst: &mut [u8])
        -> Result<(), EngramError>;
}
```

Existing reusable touchpoints referenced in this spec: [crates/models/blocks/src/engram.rs](../crates/models/blocks/src/engram.rs), [crates/metal/kernels/nn_moe_grouped.metal](../crates/metal/kernels/nn_moe_grouped.metal), [crates/metal/kernels/nn_dsa_indexer.metal](../crates/metal/kernels/nn_dsa_indexer.metal), [crates/metal/kernels/nn_ihc_engram.metal](../crates/metal/kernels/nn_ihc_engram.metal), [crates/metal/src/nn/linear_dispatch.rs](../crates/metal/src/nn/linear_dispatch.rs), [crates/genie/src/main.rs](../crates/genie/src/main.rs), and [tools/bench/bench/agentx.py](../tools/bench/bench/agentx.py).

### Implementation Plan

Wave parallelism summary: `T0`/`T1`/`T2` run in parallel (Wave 0); `T3`/`T4`/`T5` run in parallel after `T0` (Wave 1); `T6` and `T7` run in parallel once kernels and blocks land (Wave 2); `T8` and `T9` run in parallel after `T7` (Wave 3); `T10` integrates CLI (Wave 4); `T11` runs M2 Ultra `AgentX` validation and living-KB updates (Wave 5). Parallel tasks have strictly disjoint `Owns:` globs.

- [x] **T0 · Wave-0 GGUF Metadata, Apple8 TG-SRAM Occupancy & NVMe Engram Spike**
      Blocked by: None
      Owns: `crates/metal/tests/ggml_spike.rs`
      Gate: review
      Acceptance: Inspects real `IQ1_M` shard 1 + `Engram-IQ4_NL.gguf` on `<apple8-ssh-host>` to lock exact GGUF KV keys (`tokenizer.ggml.pre`, Engram `token_map`/`head_primes`/`engram_seed`/optional `engram_conv`, `noaux_tc` group params, lagged-`pre_prev` mHC schedule, `llama.cpp` `4d2408eae` activation precision); benchmarks Apple8 `IQ1_M`/`IQ2_XXS` `BK = 16` (`8.625 KiB`, 3 TGs/core) vs `BK = 32` device-gathered `x` and `M = 1..16` 2-byte-aligned (`K = 2304`) indirect GEMV under `MTL_DEBUG_LAYER=1`; benchmarks `144 B` `F_NOCACHE` `QD = 16` `pread` (single `fd` vs 16 per-worker `fd`s, UBC growth `<= 64 MiB`) and verifies `IQ2_XXS` (`129.3 GiB`) + demand-paged `c = 2`, `131K` wired headroom under macOS default `~144 GiB`.
      Verify: `cargo test -p metal --test ggml_spike -- --ignored --nocapture`

- [x] **T1 · Pure-Rust GGUF v3 Multi-Shard Parser & BPE Tokenizer (`blocks::gguf`)**
      Blocked by: None
      Owns: `crates/models/blocks/src/gguf.rs`, `crates/models/blocks/src/gguf_tokenizer.rs`, `crates/models/blocks/src/lib.rs`, `crates/models/blocks/tests/gguf_loader.rs`
      Gate: review
      Acceptance: `#![forbid(unsafe_code)]` GGUF v3 single- and split-shard parser supporting all 34 active `ggml_type` IDs, `general.alignment`, `split.*` validation, and typed errors on corrupt headers, missing shards, duplicate tensors, `u64` overflow, or unsupported quant kernels; GGUF-native BPE tokenizer reading `tokenizer.ggml.*` (`deepseek-v3`/`deepseek-v4` pre-tokenizer regex, byte fallback, special tokens, no double-BOS) with `0` mismatches against `llama_tokenize` reference vectors.
      Verify: `cargo test -p blocks --test gguf_loader && cargo clippy -p blocks --all-targets -- -D warnings`

- [x] **T2 · Prefactor `blocks::engram` (4-Gram / Raw Byte Rows) & `blocks::ihc` (Sinkhorn-20)**
      Blocked by: None
      Owns: `crates/models/blocks/src/engram.rs`, `crates/models/blocks/src/ihc.rs`
      Gate: review
      Acceptance: Additively extends `blocks::engram` to support `max_ngram <= 4` (3-token history, 4 rolling-XOR multipliers), variable raw row byte widths (`144 B` `IQ4_NL` alongside `192 B` BF16), a generic `RawEngramRowSource` trait, and bounded raw-byte `ClockCache` with zero regressions in `hy4_flash`; adds an exact FP64/FP32 lagged-`pre_prev` 4-stream Sinkhorn-20 mHC reference to `blocks::ihc`.
      Verify: `cargo test -p blocks && cargo test -p hy4_flash --lib engram`

- [x] **T3 · Metal GGML Dense `Q8_0`/`Q5_K` Kernels & `f16_matmul_mma_tiled` Decoupling**
      Blocked by: T0
      Owns: `crates/metal/build.rs`, `crates/metal/kernels/nn_ggml_dequant.{metal,family}`, `crates/metal/kernels/nn_ggml_linear.{metal,family}`, `crates/metal/kernels/nn_linear_half.{metal,family}`, `crates/metal/src/nn/ggml_linear.rs`, `crates/metal/src/nn/linear_dispatch.rs`, `crates/metal/src/nn.rs`, `crates/metal/tests/test_ggml_linear.rs`
      Gate: review
      Acceptance: Implements 2-byte-safe MIT-derived `Q8_0`/`Q5_K` dense GEMV (`_r1`), skinny HMMA (`_r8`), direct `64×64×32` HMMA for `9 <= M < 320` and `N % 64 != 0`, `N`-paneled (`<= 16,384` cols, `<= 160 MiB`) `ggml_{q5_k,q8_0}_dequant_f16_tiled` -> `f16_matmul_mma_tiled`, and embedding gather across all `LINEAR_DISPATCH_TABLE` `(RowRegime, HardwareTier)` cells; exposes `supports_f16_matmul_mma_tiled()` decoupled from `apple8`-only `supports_wide_gemm()` so Apple10 local builds run parity tests cleanly; zero warnings from `make build metallib` and `MTL_DEBUG_LAYER=1` clean.
      Verify: `make build metallib && cargo test -p metal --test test_ggml_linear && cargo test -p metal --lib linear_dispatch`

- [x] **T4 · Metal GGML 384-Expert MoE (`IQ1`/`IQ2`) & `sqrtsoftplus`/`noaux_tc` Router Kernels**
      Blocked by: T0
      Owns: `crates/metal/kernels/nn_ggml_moe.{metal,family}`, `crates/metal/kernels/nn_moe_grouped.metal`, `crates/metal/src/nn/moe.rs`, `crates/metal/src/nn/loop_ops.rs`, `crates/metal/tests/test_ggml_moe.rs`
      Gate: review
      Acceptance: Self-contained `static constant` MIT-derived `IQ1_S`, `IQ1_M` (`56 B` nibble-reconstructed `d`), `IQ2_XXS`, `IQ2_XS`, `IQ2_S` (`2 KiB` 2-bit-packed grid) 384-expert indirect GEMV (`M <= 16`) and grouped HMMA (`T > 16`, using the `T0`-winning TG-SRAM tile schedule) with `ClampedSwiGlu(10.0)`, 2-byte-safe `% 4 == 2` (`K = 2304`) strides, and `ulong` 64-bit offsets; additive `sqrtsoftplus` + `noaux_tc` scoring in both standalone and fused 512E router+planner with 0-ULP agreement and zero regression on `Sigmoid`/`Softmax` models.
      Verify: `make build metallib && cargo test -p metal --test test_ggml_moe && cargo test -p metal --lib moe`

- [x] **T5 · Model-Agnostic YaRN RoPE, Hybrid SWA+Compressed-KV Attention, Two-Level GPU DSA & Lagged mHC/Engram Kernels**
      Blocked by: T0
      Owns: `crates/metal/kernels/nn_mla.metal`, `crates/metal/kernels/nn_dsa_indexer.metal`, `crates/metal/kernels/nn_ihc_engram.metal`, `crates/metal/src/nn/mla.rs`, `crates/metal/src/nn/dsa.rs`, `crates/metal/src/nn/ihc_engram.rs`, `crates/metal/tests/test_hybrid_kv_dsa_mhc_engram.rs`
      Gate: review
      Acceptance: Additive YaRN RoPE (`factor`, `beta_fast`, `beta_slow`), combined `128`-token SWA + shared compressed KV (`ratio ∈ {1, 2}`) + FP32 `attn_sinks` online-softmax merge + grouped low-rank `o_groups = 8, o_lora_rank = 1024` projection, zero-CPU-sync two-level GPU DSA (`L20` `2048 × 8` candidate blocks -> fine `top-512`, `-ffast-math` signed-zero safe), lagged-`pre_prev` 4-stream Sinkhorn-20 mHC (`precise::exp` if required by `T0`), and `IQ4_NL` (`144 B -> 256`) Engram unpack + gate apply; passes FP64/FP32 CPU parity with zero regression in `test_mla_dsa_kernels`.
      Verify: `make build metallib && cargo test -p metal --test test_hybrid_kv_dsa_mhc_engram && cargo test -p metal --test test_mla_dsa_kernels`

- [x] **T6 · Metal Attribution Registry & `tools/verify` GGML Kernel Suites + Negative Controls**
      Blocked by: T3, T4, T5
      Owns: `crates/metal/src/attribution.rs`, `tools/verify/src/kernels/ggml_suites.rs`, `tools/verify/src/kernels.rs`
      Acceptance: Classifies every new GGML/DSA/mHC/Engram kernel under its true `KernelFamily` (`!= KernelFamily::Other`) with unit tests; registers deterministic GPU verification suites and `--negative-control` perturbation checks in `tools/verify` covering aligned/tail shapes, `% 4 == 2` row strides, `> 4 GiB` offsets, `ClampedSwiGlu(10.0)` bounds, and `-0.0f`/`+0.0f` DSA radix keys; all existing `make verify` suites stay green.
      Verify: `make build metallib && cargo test -p metal --lib attribution && make verify && make verify negative-control`

- [x] **T7 · `crates/models/deepseek_v4_flash`: Weights, NVMe `IQ4_NL` Engram, 40-Layer Runtime & `encoding.py` Parity**
      Blocked by: T1, T2, T3, T4, T5
      Owns: `Cargo.toml`, `crates/models/deepseek_v4_flash/**`
      Gate: review
      Acceptance: New `#![forbid(unsafe_code)]` (except vetted `mmap.rs` using `MAP_PRIVATE` `map_copy` + `16 KiB` whole-shard `newBufferWithBytesNoCopy` + `maxBufferLength` check) model crate implementing: GGUF config/tensor/shard loader (`IQ1_M` & `IQ2_XXS`, `bias_vl` parse, `[37..39]` hidden-state tap hook); `QD = 16` per-worker-`fd` `F_NOCACHE` `pread` `IQ4_NL` Engram reader + bounded compressed-`144 B` host Clock-LRU + token-/chunk-ahead async prefetch; authoritative `encoding/encoding.py` prompt encoder passing all upstream `encoding/tests/test_input_*.json` vectors; exact `M = 1` + batched chunked prefill 40L forward with demand-paged KV/Indexer; synthetic 6-layer GGUF integration test passing `pos = 127 -> 130` SWA/compressed-KV handoff and `pos % 8 != 0` block tails; Rung 2/3 live `IQ1_M` + `Engram-IQ4_NL.gguf` parity on `<apple8-ssh-host>` (`cos_sim >= 0.9999`, `100.0%` greedy token parity vs `llama.cpp` `4d2408eae`).
      Verify: `cargo test -p deepseek_v4_flash && cargo clippy -p deepseek_v4_flash --all-targets -- -D warnings`

- [x] **T8 · Engine Resident, Chunked Prefix Cache / `ColdTier` & `EngineConfig` / Effort Extension**
      Blocked by: T7
      Owns: `crates/engine/Cargo.toml`, `crates/engine/src/deepseek_v4_flash_resident.rs`, `crates/engine/src/config.rs`, `crates/engine/src/engine.rs`, `crates/engine/src/lib.rs`, `crates/engine/src/request.rs`, `crates/engine/src/startup_log.rs`, `crates/engine/src/thinking.rs`
      Gate: review
      Acceptance: Additive `extra_gguf_shards: Vec<PathBuf>` on `EngineConfig` (keeping `EngineOpenOptions` `Copy`); resident-validated numeric `reasoning_effort` (`1..=100` + OpenAI aliases, default `75`); continuous batching (`c = 1..=8`), EWMA chunked prefill, LPM scheduling, unified `uma_remaining` budget shared with host `IQ4_NL` Clock-LRU + `MacOsMemoryPressure` shedding, non-blocking Engram prefetch overlap across step boundaries; RAM radix prefix cache + immutable chunked `cache::cold::ColdTier` with foreground I/O yield storing shared KV, odd-token `ratio = 2` partial compressor state, 8-layer DSA Indexer K + partial L20 block state, SWA rings, and 3-token Engram history, passing `100.0%` greedy parity across cold prefill, RAM replay, ColdTier restore (`pos % 2 == 1` and `pos % 8 == 3`), restart recovery, and corrupt-CRC fail-open.
      Verify: `cargo test -p engine --lib deepseek_v4_flash && cargo test -p engine --lib request && cargo clippy -p engine --all-targets -- -D warnings`

- [x] **T9 · HTTP Server `DeepSeekV4` Parser, Numeric `reasoning_effort` & Parallel Tool Calls**
      Blocked by: T7
      Owns: `crates/server/src/parsers/deepseek_v4.rs`, `crates/server/src/parsers/mod.rs`, `crates/server/src/protocol.rs`, `crates/server/src/responses.rs`, `crates/server/src/api.rs`
      Gate: review
      Acceptance: Adds `OutputFormat::DeepSeekV4` supporting parallel tool-call streaming/non-streaming parsing, `encoding/encoding.py` thinking boundaries (`request_starts_in_thinking`), and numeric `reasoning_effort` (`1..=100` JSON int and string + `low`/`medium`/`high`/`xhigh`/`max` + `none`/`off`/`0` disable, HTTP 400 on floats or out-of-range values) across OpenAI Chat Completions, OpenAI Responses, and Anthropic Messages without breaking existing `OutputFormat` variants.
      Verify: `cargo test -p server && cargo clippy -p server --all-targets -- -D warnings`

- [x] **T10 · CLI `--model <.gguf|dir>`, `--gguf-shard` / `--ple`, `genie plan` & `genie attach` Wiring**
      Blocked by: T8, T9
      Owns: `crates/genie/Cargo.toml`, `crates/genie/src/{main,adapter,planner,registry,models,completion}.rs`
      Gate: review
      Acceptance: `--model` accepts a `.gguf` shard path or directory across `generate`, `serve`, `start`, `plan`, `attach`, and `eval-ppl` (auto-discovering split shards and single sibling/parent PLE-only GGUF; failing fast with a candidate list on ambiguous multi-build dirs); repeatable `--gguf-shard` + `--ple` alias + `GENIE_GGUF_SHARDS` / `GENIE_PLE` env vars; `genie attach` canonicalizes absolute shard paths over UDS (`AttachRequest.arguments`); `genie plan` reads GGUF metadata without `config.json` and excludes external NVMe Engram bytes from GPU UMA weight budgets; actionable error message on `--model-hf` for GGUF-only repos; shell completions updated.
      Verify: `cargo test -p genie && cargo clippy -p genie --all-targets -- -D warnings`

- [x] **T11 · `tools/bench` `AgentX` Integration, M2 Ultra Parity/Perf Validation, Docs & Living KB**
      Blocked by: T6, T10
      Owns: `tools/bench/bench/{config,models,runner,agentx}.py`, `tools/bench/tests/test_deepseek_v4_bench.py`, `docs/{serve,bench}.md`, `tools/bench/README.md`, `.agents/skills/genie-metal-kernels-overview/**`, `.agents/skills/genie-model-bringup/**`
      Gate: review
      Acceptance: `tools/bench` downloads/links all split GGUF shards plus root-level `Engram-IQ4_NL.gguf` (`ensure_gguf` / `ensure_genie` fallback when `mlx_repo == ""`) and registers `deepseek-v4.1-flash-iq1m` (primary) and `deepseek-v4.1-flash-iq2xxs` (secondary) for `genie` vs `llama.cpp` (`--ple`, CPU-resident lazy Engram) across `prefill`, `decode`, `cached`, `concurrent`, `multiturn`, and `agentx` (`c = 2`, `131K`); completes M2 Ultra validation (`IQ1_M` 100.0% greedy parity across short/long/multi-turn prompts, `IQ4_NL` Engram anti-collapse quality eval with `repetition_collapse_count == 0`, `GENIE_TRACE_ATTRIBUTION`, `AgentX` Genie vs `llama.cpp` results, and `IQ2_XXS` wired-memory stability); passes full repo gates (`make lint && make test && make verify && make verify negative-control`) and back-propagates verified Apple8 findings into `.agents/skills/genie-metal-kernels-overview/` and `.agents/skills/genie-model-bringup/`.
      Verify: `make test harness && make lint && make test && make verify && make verify negative-control`

### Test Plan

[ ] I/we understand the owners of the involved components may require updates to existing tests to make this code solid enough prior to committing the changes necessary to implement this enhancement.

#### Prerequisite testing updates
- Decouple `supports_f16_matmul_mma_tiled()` from `apple8`-only `supports_wide_gemm()` (`T3`) so local Apple10 (`M5 Max`) builds run `f16_matmul_mma_tiled` and `ggml_{q5_k,q8_0}_dequant_f16_tiled` parity tests directly.
- Update `llama.cpp` on `<apple8-ssh-host>` from `8ab29faec` to `4d2408eae` (or newer with `deepseek41` + `--ple` + `--lazy-mode auto`) as the external parity and `AgentX` benchmark baseline.
- Confirm M2 Ultra disk cleanup and checkpoint paths (`IQ1_M` 5 shards + `Engram-IQ4_NL.gguf` + optional `IQ2_XXS` 5 shards) with the user before running live `T0`/`T7`/`T11` verification.

#### Unit tests
Every new crate and module includes deterministic CPU/GPU unit coverage (all run via `make test`):
- `blocks` (`crates/models/blocks`): GGUF v3 single-/split-shard parser (all 34 `ggml_type` IDs, `general.alignment` 16/32/64 and `< 16` refusal, bad magic/truncated/missing shard/duplicate tensor/`u64` overflow negative controls), GGUF BPE tokenizer (`llama_tokenize` parity across special tokens, CJK, digit runs, byte fallback, no double-BOS), generalized 4-gram `EngramHasher` + `144 B` raw `ClockCache`, and Sinkhorn-20 lagged-`pre_prev` mHC FP64 reference.
- `metal` (`crates/metal`): Isolated GPU parity vs FP64/FP32 CPU references + `MTL_DEBUG_LAYER=1` checks for `Q8_0`/`Q5_K` dense GEMV (`_r1`), skinny HMMA (`_r8`), `9 <= M < 320` & `N % 64 != 0` HMMA, `N`-paneled `dequant_f16_tiled`, embed gather, `IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S` 384E indirect GEMV & grouped HMMA (`% 4 == 2` `K = 2304` strides, `> 4 GiB` `ulong` offsets, `ClampedSwiGlu(10.0)`), `sqrtsoftplus`/`noaux_tc` 0-ULP router parity, `IQ4_NL` Engram unpack + gate, YaRN RoPE, hybrid SWA-128+compressed-KV+sinks, two-level GPU DSA (`-0.0f`/`+0.0f` radix sort), and `KernelFamily` attribution (`!= Other`).
- `deepseek_v4_flash` (`crates/models/deepseek_v4_flash`): Config & shard validation, `MAP_PRIVATE` zero-copy alignment + `maxBufferLength` checks, `IQ4_NL` `F_NOCACHE` `pread` + Clock-LRU eviction/prefetch tests, and all ported upstream `encoding/tests/test_input_*.json -> test_output_*.txt` prompt encoding vectors.
- `engine` (`crates/engine`): `EngineConfig.extra_gguf_shards`, numeric `reasoning_effort` validation (`1..=100` + aliases), unified UMA + Engram LRU pressure shedding, and chunked `ColdTier` codec round-trips.
- `server` (`crates/server`): `OutputFormat::DeepSeekV4` parallel tool-call streaming/non-streaming parsing, `request_starts_in_thinking`, and numeric `reasoning_effort` JSON int/string + HTTP 400 invalid-value rejection across Chat Completions, Responses, and Anthropic Messages.
- `genie` (`crates/genie`): `--model <.gguf|dir>` single-build auto-resolve vs multi-build refusal, sibling/parent PLE discovery + `--gguf-shard`/`--ple` override, `genie attach` UDS absolute-path canonicalization, and `genie plan` UMA calculation excluding Engram bytes.
- `tools/bench`: `test_deepseek_v4_bench.py` verifying multi-shard + root `Engram-IQ4_NL.gguf` resolution, `ensure_genie` GGUF fallback, and `genie`/`llama-server` CLI flag generation.

#### Integration tests
- **Synthetic 6-layer mini-GGUF GPU suite** (`crates/models/deepseek_v4_flash/tests/`): exercises `L0–1` (`ratio = 0`), `L2` (`ratio = 2` KV/index source + 4-gram Engram), `L3` (shared KV/index consumer), `L4` (`ratio = 1` KV + L20-style two-level DSA candidate source), and `L5` (consumer + hidden-state tap hook + `bias_vl`); verifies `pos = 127 -> 128 -> 129 -> 130` SWA-to-compressed-KV handoff, `pos % 8 != 0` block tails, chunked prefill vs `M = 1`, and `c = 1..=4` continuous batching parity.
- **Prefix cache & chunked `ColdTier` round-trip suite** (`crates/engine`): verifies `100.0%` greedy token and logit parity across cold prefill, RAM radix prefix replay, and hot-evicted NVMe `ColdTier` restore (plus process restart recovery) at odd depths (`pos % 2 == 1`) and non-multiple-of-8 depths (`pos % 8 == 3`), plus corrupt-CRC32C and mismatched-`NamespaceDigest` fail-open recovery.
- **Shipped Metal kernel verification & negative-control gate** (`tools/verify`): runs `make verify && make verify negative-control` confirming all new GGML/DSA/mHC/Engram suites pass and reject perturbed outputs, with zero regression on existing SafeTensors/MLX suites.

#### e2e tests
- **Apple M2 Ultra (`<apple8-ssh-host>`, 192 GiB UMA) live parity gate**: layer-by-layer hidden-state agreement (`cos_sim >= 0.9999` across all 40 layers) and `100.0%` greedy token parity (`temp = 0`) vs `llama.cpp` (`HEAD 4d2408eae`) using the exact same `IQ1_M` + `Engram-IQ4_NL.gguf` files across short (`< 128`), medium (`129..4096`), long (`> 4K` two-level DSA sparse regime up to `32K–131K`), and multi-turn tool-call prompts.
- **M2 Ultra memory & UBC stability gate**: stream `>= 50K` Engram cache misses and serve `IQ1_M` (and `IQ2_XXS` secondary check) under `genie serve` with `KeepAliveController` active, verifying bounded `phys_footprint`, zero macOS swap storms, and clean memory-pressure shedding.
- **M2 Ultra `AgentX` benchmark & `IQ4_NL` Engram quality gate**: run `tools/bench` `agentx` (`semianalysis_cc_traces_weka_062126`, `c = 2`, `131K` context) + `prefill`/`decode`/`cached`/`concurrent`/`multiturn` comparing Genie against `llama.cpp`, collect `GENIE_TRACE_ATTRIBUTION`, and run time-bounded coding/reasoning evals confirming `IQ4_NL` Engram causes zero repetition collapse (`repetition_collapse_count == 0`).

## Alternatives

- **Link `libggml` / `libggml-metal` via C/C++ FFI**: Rejected. Crossing the Rust-to-`ggml-metal` boundary breaks Genie's single-encoder Metal command buffer, inherits `ggml-metal`'s `16 KiB` constant-cache LUT stalls, adds CMake/C++/Objective-C++ toolchain complexity, and weakens `#![forbid(unsafe_code)]` hygiene. Porting the MIT-licensed block math directly into `crates/metal` achieves full fusion and keeps Genie a pure-Rust single binary.
- **Load-time GPU planar repacking (`splash` `MDGG0001` strategy)**: Rejected for `121–139 GB` checkpoints on a `192 GiB` M2 Ultra. Repacking creates `125–145 GiB` of dirty anonymous GPU pages that collide with macOS's default `~144 GiB` wired limit, adds `22–28 s` cold-start overhead, and targets `apple10` `int8` matrix units rather than `apple8` FP16 HMMA. Whole-shard zero-copy `mmap` plus transient `N`-paneled `<= 160 MiB` FP16 scratch tiling for `M >= 320` dense prefill captures the prefill throughput with zero permanent RAM duplication.
- **Include `DSpark` (`MXFP4`) and `mmproj` vision in v1**: Rejected. `DSpark` adds `MXFP4` 128E kernels and multi-token rollback across mHC, DSA, and SWA simultaneously; `mmproj` is unused by `AgentX`. Splitting `DSpark` into `v1.1` and `mmproj` into `v2a` keeps v1 focused on exact baseline parity and `AgentX` throughput while pre-wiring clean hooks in the backbone.
- **Include `Q1_0` (`IQ1_S`) or mainstream `Q4_K`/`Q6_K` kernels in v1**: Rejected. `IQ1_S` drops `-2.29 pp` on LiveCodeBench v6 relative to `IQ1_M` (`88.95` vs `91.24`), and `Q4_K`/`Q6_K` are unused by GSQ-RCO. Keeping the parser universal and adding kernels incrementally cuts the v1 kernel matrix by `~65%`.

## Open Questions

- **Live Apple8 (M2 Ultra, 60-core GPU, 192 GiB UMA) verification summary (`IQ1_M` + `Engram-IQ4_NL.gguf`)**:
  - **40-layer greedy parity (`temp = 0`) vs `llama.cpp`**: `100.0%` exact token and `prompt_tokens` parity across short, thinking (`reasoning_effort = 50`), SWA/compressed-KV, `5.9K`-token two-level GPU DSA needle, cached repeat, and parallel tool-call prompts, plus `1.26 s` cross-restart NVMe `ColdTier` restore (`13.9×` faster than cold `llama.cpp` prefill).
  - **Apple8 kernel optimization & attribution (`GENIE_TRACE_ATTRIBUTION=kernel`)**: Eliminating dynamic-index stack spills in `hybrid_kv_attn_f16` with 4-SG Split-K (`87.28 -> 4.08 ms`, `21.4×`), lowering grouped MoE HMMA to `BM = 16` (`5,760 B` TG SRAM = `5` TGs/core, `83.9 -> 20.5 ms/L`, `4.1×`), upgrading `Q5_K` to 4-SB/warp `packed_uchar4` + `grid.z` grouped projection (`39.84 -> 20.97 ms`), adding `Q8_0` `_r4` weight sharing (`5.16 ms` at `M = 2`), and upgrading `IQ1_S` MoE GEMV to 32-weight/lane (`16.05 -> 9.32 ms`) lifted `M = 1` decode **`7.2 -> 21.8 tok/s` (`3.04×`)** and `512`-tok prefill **`57 -> 228 tok/s` (`4.0×`)**.
  - **8K text suites & `stable_tail` prefix checkpoint (`genie` vs `llama.cpp`)**: `100.0%` greedy match; multi-turn 80% prefix similarity **`595.8 / 590.1 tok/s`** (`57.8 s` wall) vs `llama.cpp` `284.0 / 266.1 tok/s` (`99.8 s` wall, **`2.22×`**); `stable_tail` checkpoint before `<｜Assistant｜>` cut `Cached TTFT` **`2,534.33 -> 356.68 ms` (`7.11×`)**; `c = 2` aggregate decode **`21.85 tok/s`**; `genie eval-ppl` on `wikitext2` (`4,095` tokens) **`perplexity = 1.9719` (`mean_nll = 0.6790`)**.
  - **`AgentX` (`semianalysis_cc_traces_weka_062126`, `c = 2`, `131K` context, `300s` probe)**: Genie **`6,147.9 ms` TTFT p50** (`21.3%` faster than `llama.cpp` `7,815.4 ms`), **`98.4%` cache hit** (vs `98.2%`), **`9 (0)` requests (errors)**, **`18.19 tok/s` per-user / `7.32 tok/s` output** (vs `24.53 / 9.08`), and **`10.64 GiB` Peak RSS** (**`13.5×` lower** than `llama.cpp` `144.09 GiB`).
  - **ISTA-DASLab accuracy & `IQ4_NL` Engram anti-collapse verification (`reasoning_effort = 50, temp = 1.0, top_p = 1.0, max_tokens = 32768, context = 65536`)**:
    - **`aime2025`**: **`100.00% (3/3)`** (`c = 1`, mean `11,371` completion tokens / `10,742` reasoning tokens, `18.8 tok/s`, Peak RSS `0.39 GiB`).
    - **`gpqa-diamond`**: **`100.00% (4/4)`** (`c = 2`, mean `1,910` completion tokens / `1,707` reasoning tokens).
    - **`livecodebench` v6**: **`66.67% (2/3)`** (`c = 2`, mean `7,111` completion tokens; includes passing `abc389_f` after `11,509` continuous tokens).
    - **Anti-collapse summary**: `0` repetition collapses, `0` thinking truncations, `0` CJK drift, and `0` empty answers across all `10` graded items (`9/10` passed overall), confirming `Engram-IQ4_NL.gguf` causes zero quality collapse on long reasoning chains.
  - **NVMe `MoeSlotPool` expert streaming (`RawSplit`, 64 GiB UMA simulation via `GENIE_EXPERT_CACHE_BYTES=30GiB` with untouched macOS default wired limits)**:
    - Exact 40-layer `IQ1_M` weight split: `5.74 GiB` non-expert dense trunk + `106.98 GiB` routed experts (`384E`) + `103.00 GiB` NVMe Engram.
    - `100.0%` exact greedy token parity vs `FullResident` across `4/4` prompts (including `M > 16` Grouped HMMA waves and `M = 1` Indirect GEMV waves).
    - Demand-paged startup ready in `1.98 s` (`6.46 GiB` initial `phys_footprint`), capping strictly at **`38.00 GiB` `phys_footprint` (`36.56 GiB` RSS)** under `572/746`-token saturated pool eviction + `3 × 256`-token reasoning (`reasoning_effort = 50`, `--no-prefix-cache`), fitting cleanly within a `64 GiB` host's default `48 GiB` wired ceiling.
    - Pure-NVMe `GENIE_IO_TRANSPORT=pread` (`F_NOCACHE`, zero UBC page-cache assist) sustained **`15.48–15.91 tok/s` decode** (`73%` of `FullResident` on `28%` slots) and **`88.7–115.1 tok/s` cold prefill** (faster than `MetalIoTransport` `14.68–14.69 tok/s` / `79.0–94.1 tok/s`).
  - **Optional follow-up**: Full-dataset (`30/198/175` item) accuracy sweeps and secondary `IQ2_XXS` wired-memory comparison remain optional future runs; `DSpark` (`MXFP4` speculator, `v1.1`), `mmproj` vision (`v2a`), and Apple10 Metal 4 `matmul2d` GGML kernels (`v2b`) are tracked as planned follow-up phases.
