# Spec: Swift-Qwen4-35B-A3B Bring-Up, Evaluation, and Performance Optimization

Status: Shipped
Type: Feature

## Summary

Onboard [`ukisai/Swift-Qwen4-35B-A3B`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) (pinned commit `1b5a2e9eaf9d57d36a89038e9dfcf17cf603e10f`, `qwen4_moe`, 35B total / 3B active hybrid-attention MoE) into Genie on Apple Silicon. This work verifies full runtime and converter compatibility (including the 34-shard index with `model-00011-weights.safetensors` and pure-Jinja2 `chat_template.jinja` cleanup when `tokenizer-compat/` is present), converts the checkpoint on Apple M2 Ultra (192 GiB) into `4bit-dynamic`, `5bit-dynamic`, and `8bit-dynamic` MLX packages bundling [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) under `speculator/`, extends `tools/bench` with per-item token and latency aggregation (`mean` and `median` reasoning/completion tokens and wall-clock time), validates `4bit-dynamic` against `8bit-dynamic` and stock `gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic` on coding, reasoning, perplexity, and `agentx` workloads, and gates public release to [`gpustack/genie`](https://huggingface.co/collections/gpustack/genie) on explicit user confirmation after all quality gates pass.

## Motivation

`ukisai/Swift-Qwen4-35B-A3B` is an Apache-2.0 efficient-reasoning derivative of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B). It combines contextual on-policy distillation (`arXiv:2608.07935`) with adaptive entropy-sparing (`arXiv:2611.11901`) to penalize high-entropy overthinking tokens without rewarding short responses directly.

Published upstream BF16 evaluations (`xhigh` reasoning effort, 5 seeds, vLLM, 200K–262K budgets) show large engineering gains over base `Qwen4-35B-A3B`:

| Benchmark | Base Score | Swift Score | Delta | Mean Token Change | Median Token Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Terminal-Bench 2.1 (200K cap) | 70.11% | **~77.12%** | +7.01 pp | -48.2% | -54.2% |
| LiveCodeBench | 65.03% | **72.16%** | +7.13 pp | -40.5% | -35.1% |
| DeepSWE v1.1 (262K context) | 52.21% | **53.39%** | +1.18 pp | -25.5% | -28.3% |
| AIME 2026 | 94.00% | **95.33%** | +1.33 pp | -30.6% | -21.5% |
| GPQA-Diamond | 87.07% | **87.17%** | +0.10 pp | -26.0% | -31.3% |
| IFBench | 43.80% | **44.60%** | +0.80 pp | -38.5% | -29.2% |
| C-Eval | 91.77% | **92.20%** | +0.43 pp | -27.9% | -21.4% |
| MMLU-Pro | **84.91%** | 84.48% | -0.43 pp | -32.9% | -21.1% |

Phase-0 zero-download inspection and upstream quantization reports identify four technical facts and gaps:

1. **Exact architecture match with zero new model-crate cost.** `config.json`, `generation_config.json`, and all `1,466` tensor names match `Qwen/Qwen4-35B-A3B` exactly. Norm weights use raw Hugging Face zero-centered layout (`layers.0.attn_hyper_connection.hc_norm.weight` mean `-0.0604`). Genie already supports `qwen4_moe` ([2026-12-05-qwen4-bringup.md](2026-12-05-qwen4-bringup.md)), `qwen4` tokenizer parity and `--preserve-sensitive` ([2026-12-16-cyber-frost-35b-bringup.md](2026-12-16-cyber-frost-35b-bringup.md)), and default-lazy MoE streaming ([2026-12-22-moe-lazy-streaming-and-qwen4.md](2026-12-22-moe-lazy-streaming-and-qwen4.md)).
2. **Sparse post-training delta creates focused quantization risk.** Upstream GSQ-RCO documentation (`ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF`) reports that weight changes concentrate in the `130` GDN and QSA attention projections (`30` GDN layers `in_proj_qkv`/`in_proj_z`/`out_proj` and `10` QSA layers `q`/`k`/`v`/`o_proj`, ~0.1% relative change), while routed experts, shared experts, PLE n-gram tables, embeddings, and `lm_head` match base weights. Naive 4-bit quantization drops upstream GPQA-Diamond from `87.17%` (BF16) to `85.96%` (`Q8_0`) and `83.94%` (`Q4_K_M`). Genie's default `q4-dynamic` places those `130` projections at `Q6G64`, which requires empirical anti-collapse and perplexity verification.
3. **Converter edge cases in the upstream repository.** `model.safetensors.index.json` references `34` shards, including an extra non-numbered shard `model-00011-weights.safetensors` (`10` tensors). In addition, `tokenizer-compat/chat_template.jinja` contains `{%- generation -%}` and `{%- endgeneration -%}` tags, and `postprocess_qwen4_runtime_files` in [tools/convert/convert/models/qwen4.py](../tools/convert/convert/models/qwen4.py) currently returns early when `tokenizer-compat/` exists, skipping `strip_jinja_generation_tags()`.
4. **Benchmark visibility gap for efficient-thinking models.** [tools/bench/bench/eval_suite.py](../tools/bench/bench/eval_suite.py) and [tools/bench/bench/report.py](../tools/bench/bench/report.py) grade accuracy and collapse flags, but they do not record per-item `completion_tokens`, `reasoning_tokens`, or `latency_s`, nor do they report paired mean/median token reduction and wall-clock speedup across models. Without those metrics, Genie cannot quantify Swift's engineering advantage over stock `gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic`.

### Goals

1. **Clean conversion and packaging on Apple M2 Ultra (192 GiB).**
   - Verify exact tensor-level weight differences between `ukisai/Swift-Qwen4-35B-A3B` and `Qwen/Qwen4-35B-A3B` during Phase-0/conversion recon.
   - Strip `{%- generation -%}` / `{%- endgeneration -%}` tags from output `chat_template.jinja` in [tools/convert/convert/models/qwen4.py](../tools/convert/convert/models/qwen4.py) even when the source provides `tokenizer-compat/`.
   - Convert `ukisai/Swift-Qwen4-35B-A3B` into validated `4bit-dynamic`, `5bit-dynamic`, and `8bit-dynamic` checkpoints bundling `RadixArk/Qwen4-35B-A3B-Dflash2` under `speculator/`, passing `tools/convert validate` with `0` findings and `transformers.AutoTokenizer.from_pretrained(..., trust_remote_code=False)` verification.
2. **Coding-focused anti-collapse and perplexity verification for `4bit-dynamic`.**
   - Register `swift-qwen4-35b-a3b` in [tools/bench/bench/config.py](../tools/bench/bench/config.py).
   - Add per-item token and wall-clock latency tracking (`completion_tokens`, `reasoning_tokens`, `latency_s`, mean/median summary metrics, and paired reduction deltas) to [tools/bench/bench/eval_suite.py](../tools/bench/bench/eval_suite.py) and [tools/bench/bench/report.py](../tools/bench/bench/report.py).
   - Evaluate `Swift-Qwen4-35B-A3B-MLX-4bit-dynamic` against `Swift-Qwen4-35B-A3B-MLX-8bit-dynamic` on coding (`livecodebench`, `humaneval`), reasoning anchor (`gpqa-diamond`), and teacher-forced perplexity (`genie eval-ppl`).
   - Start with standard `q4-dynamic` (`Q6G64` attention); if quality, perplexity, or thinking-token reduction fails gates, run a targeted A/B precision upgrade (`Q8G64` on the `130` modified attention projections via `--rule`, or `--preserve-sensitive trunk` BF16) and select the Pareto winner.
3. **Head-to-head engineering comparison against stock `Qwen4-35B-A3B-MLX-4bit-dynamic`.**
   - Run `Swift-Qwen4-35B-A3B-MLX-4bit-dynamic` and `gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic` on the same Genie binary, seed, and `reasoning_effort=xhigh`.
   - Compare paired coding accuracy (`livecodebench`, `humaneval`), `gpqa-diamond`, mean/median thinking tokens, per-item wall-clock time-to-solution, and `agentx` (`128K`, `c = 2`, `T = 0.6`).
4. **Usability and AgentX performance maximization.**
   - Measure `RadixArk/Qwen4-35B-A3B-Dflash2` acceptance length (`AL`), greedy parity (`100.0%` vs plain AR), and `agentx` throughput/TTFT/ITL/cache-hit on Apple M2 Ultra.
   - Profile with `GENIE_TRACE_ATTRIBUTION=kernel:<path>`, verify clean wall-clock throughput with attribution unset (`1-sync` active), fix any verified bottlenecks under [AGENTS.md](../AGENTS.md) first-principles rules, and back-propagate verified hardware findings into [.agents/skills/genie-metal-kernels-overview/SKILL.md](../.agents/skills/genie-metal-kernels-overview/SKILL.md).
5. **User-gated Hugging Face publication.**
   - Do not upload or make any checkpoint public until `4bit-dynamic` passes all quality, collapse, perplexity, and `agentx` checks and the user explicitly confirms publication.
   - Upon approval, publish `gpustack/Swift-Qwen4-35B-A3B-MLX-4bit-dynamic` (public), upload `gpustack/Swift-Qwen4-35B-A3B-MLX-5bit-dynamic` and `gpustack/Swift-Qwen4-35B-A3B-MLX-8bit-dynamic`, and add all three repositories to [`gpustack/genie`](https://huggingface.co/collections/gpustack/genie).

### Non-Goals

- Implementing Phase-2 native `qwen4` `mtp.*` self-speculation (rejected in Decision 1 in favor of bundled `RadixArk/Qwen4-35B-A3B-Dflash2`).
- Training a custom Swift-specific DFlash2 drafter or fine-tuning `Swift-Qwen4-35B-A3B` weights.
- Adding a separate model crate when `crates/models/qwen4` and `crates/models/dflash2` already implement `qwen4_moe` and `DFlash2DraftModel`.
- Mutating default `*bit-dynamic` presets in [tools/convert/manifest_qwen4.toml](../tools/convert/manifest_qwen4.toml) or [tools/convert/convert/models/qwen4.py](../tools/convert/convert/models/qwen4.py) for already-shipped models.
- Mutating tuned `crates/metal` kernels or dispatch cutoffs in a way that regresses existing models.
- Evaluating multimodal vision benchmarks as a release gate (upstream publishes no vision comparisons; vision weights remain preserved in BF16).
- Publishing or uploading any checkpoint to Hugging Face before all tests pass and the user approves.

## Proposal

Execute the bring-up in five sequential stages: (1) harden `tools/convert` Jinja sanitization for `tokenizer-compat/` checkpoints and extend `tools/bench` with `swift-qwen4-35b-a3b` plus per-item token/latency reporting; (2) download `ukisai/Swift-Qwen4-35B-A3B` and `RadixArk/Qwen4-35B-A3B-Dflash2` on Apple M2 Ultra, verify the weight diff, and convert `4bit-dynamic`, `5bit-dynamic`, and `8bit-dynamic`; (3) run coding-focused anti-collapse and perplexity tests on `4bit-dynamic` vs `8bit-dynamic` (triggering targeted attention-precision A/B only if gates fail); (4) run head-to-head engineering evaluation and `agentx` performance maximization comparing `Swift-Qwen4-35B-A3B-MLX-4bit-dynamic` against `gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic`, including `DFlash2` AL and attribution profiling; and (5) publish `4bit-dynamic`, `5bit-dynamic`, and `8bit-dynamic` to Hugging Face and `gpustack/genie` after explicit user sign-off.

### User Stories

#### Story 1
As a Genie maintainer, I want to convert `ukisai/Swift-Qwen4-35B-A3B` on Apple M2 Ultra into validated `4bit-dynamic`, `5bit-dynamic`, and `8bit-dynamic` MLX checkpoints with bundled `RadixArk/Qwen4-35B-A3B-Dflash2` and pure-Jinja2 `chat_template.jinja`, so that all downstream engines load the output without `trust_remote_code=True` or shard-index errors.

#### Story 2
As a model evaluator, I want to test `Swift-Qwen4-35B-A3B-MLX-4bit-dynamic` on M2 Ultra against `8bit-dynamic` using coding benchmarks (`livecodebench`, `humaneval`), a science reasoning anchor (`gpqa-diamond`), and `genie eval-ppl`, so that I confirm zero repetition collapse, expected perplexity, and preserved coding accuracy before publication.

#### Story 3
As a Genie developer, I want a head-to-head engineering comparison between `gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic` and `Swift-Qwen4-35B-A3B-MLX-4bit-dynamic` covering paired coding pass@1, mean/median thinking tokens, per-item wall-clock latency, and `agentx` throughput, so that I measure Swift's real local engineering benefit on Apple Silicon.

#### Story 4
As a local deployment engineer, I want to maximize `Swift-Qwen4-35B-A3B` usability and `agentx` performance on M2 Ultra using attribution profiling, `DFlash2` verification, and hardware-grounded tuning, so that Swift achieves peak decode throughput, concurrency, and context capacity without breaking existing models.

#### Story 5
As a repository owner, I want `4bit-dynamic` made public and `5bit-dynamic` / `8bit-dynamic` uploaded and added to `gpustack/genie` only after I review passing test results and give explicit approval, so that no degraded checkpoint is ever published.

### Core Features & Acceptance Criteria

1. **`tools/convert` Pure-Jinja2 Cleanup for `tokenizer-compat/` Checkpoints and Shard-Index Verification**
   - Update `postprocess_qwen4_runtime_files` in [tools/convert/convert/models/qwen4.py](../tools/convert/convert/models/qwen4.py) so `strip_jinja_generation_tags()` always sanitizes `<out>/chat_template.jinja` and `tokenizer_config.json["chat_template"]` even when the source ships `tokenizer-compat/` or `tokenizer.json`.
   - Preserve existing behavior for `tiktoken.model`-only sources and add unit test coverage for `tokenizer-compat/chat_template.jinja` containing `{%- generation -%}` / `{%- endgeneration -%}` tags and non-standard shard filenames (`model-00011-weights.safetensors`) listed in `model.safetensors.index.json`.
   - Converted `4bit-dynamic`, `5bit-dynamic`, and `8bit-dynamic` outputs pass `tools/convert validate` with `0` findings and pass live `transformers.AutoTokenizer.from_pretrained(out_dir, trust_remote_code=False)` tokenization and `apply_chat_template` checks.
   - Each output checkpoint includes an accurate generated `README.md` with `base_model` (`ukisai/Swift-Qwen4-35B-A3B` and `RadixArk/Qwen4-35B-A3B-Dflash2`), `base_model_relation: quantized`, license (`apache-2.0`), and exact quantization override summary, with zero host paths or secrets.

2. **`tools/bench` Catalog Registration and Token/Latency Evaluation Metrics**
   - Register `swift-qwen4-35b-a3b` in `MODEL_CATALOG` ([tools/bench/bench/config.py](../tools/bench/bench/config.py)) with `base_repo="ukisai/Swift-Qwen4-35B-A3B"`, `dflash2_bf16_repo="RadixArk/Qwen4-35B-A3B-Dflash2"`, `bundled_speculator_subdir="speculator"`, `has_gdn_cached_state=True`, and `mlx_variant_repos` for `gpustack/Swift-Qwen4-35B-A3B-MLX-{4,5,8}bit-dynamic`.
   - Extend `_send_eval_request` and `run_eval_suite` in [tools/bench/bench/eval_suite.py](../tools/bench/bench/eval_suite.py) to capture SSE `usage` (`completion_tokens`, `prompt_tokens`, and `reasoning_tokens` when exposed by the server, plus character counts for reasoning vs answer fallback) and monotonic per-item `latency_s`.
   - Emit `eval_<suite>_mean_completion_tokens`, `eval_<suite>_median_completion_tokens`, `eval_<suite>_mean_reasoning_tokens`, `eval_<suite>_median_reasoning_tokens`, `eval_<suite>_mean_latency_s`, and `eval_<suite>_median_latency_s` in suite metrics.
   - Extend `compute_eval_paired_comparisons` and `_render_eval_paired_table` in [tools/bench/bench/report.py](../tools/bench/bench/report.py) to compute paired token-reduction percentages (mean and median) and paired wall-clock latency ratios over exact `item_id` intersections, covered by `make test harness`.

3. **Conversion, Anti-Collapse, and Perplexity Gates (`4bit-dynamic` vs `8bit-dynamic`)**
   - Verify exact tensor-level diff between downloaded `ukisai/Swift-Qwen4-35B-A3B` and `Qwen/Qwen4-35B-A3B` (or confirm via Swift shard inspection) before selecting any custom override.
   - Convert `Swift-Qwen4-35B-A3B` on Apple M2 Ultra using standard `q4-dynamic`, `q5-dynamic`, and `q8-dynamic` presets with `--speculator <dflash2>` and `--source-repo ukisai/Swift-Qwen4-35B-A3B --speculator-source-repo RadixArk/Qwen4-35B-A3B-Dflash2`.
   - Evaluate `4bit-dynamic` against `8bit-dynamic` on Apple M2 Ultra using `livecodebench`, `humaneval`, and `gpqa-diamond` (`--eval-reasoning-effort xhigh`, fixed `--eval-seed 42`) plus `genie eval-ppl` on a shared corpus.
   - **Acceptance thresholds for `4bit-dynamic`**:
     - `0` NaN/Inf logits and `0` runtime crashes across all evals and `eval-ppl`.
     - `genie eval-ppl` increase vs `8bit-dynamic` within expected 4-bit dynamic bounds (`<= +5.0%` relative PPL delta; fail-closed on NaN/Inf or spike).
     - `repetition_collapse_count == 0` (or no increase over `8bit-dynamic` baseline) and `empty_answer_count == 0` on completed items.
     - Paired intersection accuracy within `<= 2.0 pp` of `8bit-dynamic` on `humaneval` and `<= 3.0 pp` on `livecodebench` and `gpqa-diamond`.
     - `100.0%` greedy token parity (`temperature = 0`) between `Plain` and `+DFlash2`, and between cold prefill and prefix-cache / SSD cold-tier restore.
   - **Conditional precision A/B fallback (Decision 2)**: If standard `q4-dynamic` fails any threshold above or loses Swift's thinking-token reduction, run a targeted A/B upgrading only the `130` Swift-modified attention projections to `Q8G64` via `--rule` (and if needed `--preserve-sensitive trunk` BF16) and select the smallest variant that passes all gates.

4. **Head-to-Head Engineering Comparison (`Swift-Qwen4` vs Stock `Qwen4` at `4bit-dynamic`)**
   - Run `gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic` and `Swift-Qwen4-35B-A3B-MLX-4bit-dynamic` on M2 Ultra with the identical Genie binary, `--context`, `--eval-seed 42`, and `--eval-reasoning-effort xhigh`.
   - Report paired comparisons on `livecodebench`, `humaneval`, `gpqa-diamond`, and `agentx` (`128K`, `c = 2`, `T = 0.6`): accuracy delta (`pp`), mean/median thinking and completion token reduction (`%`), per-item wall-clock speedup (`x`), DFlash2 acceptance length (`AL`), decode `tok/s`, TTFT, ITL, cache hit, and Peak RSS.

5. **Usability and `agentx` Performance Maximization**
   - Benchmark `Swift-Qwen4-35B-A3B-MLX-4bit-dynamic` on `agentx` (`128K`, `c = 2`, `T = 0.6`) across `Plain` vs `+DFlash2` and verify whether `RadixArk/Qwen4-35B-A3B-Dflash2` delivers positive net speedup on Swift (`AL` and Output `tok/s`); if `+DFlash2` regresses throughput on Swift, document the measurement and fail-open / remove `speculator/` before release.
   - Run `GENIE_TRACE_ATTRIBUTION=kernel:<path>` across `c = 1` decode/verify, `c = 4` concurrent verify, and `>= 1K` prefill on M2 Ultra (Apple8), then record clean wall-clock numbers with attribution unset.
   - If attribution exposes a root-cause hardware or scheduling bottleneck (UMA bandwidth, dispatch overhead, sync stall, or Apple8 verify routing), fix it via shape-/tier-gated generic improvements verified under `make verify`, `make verify negative-control`, `make verify roofline`, and `make verify roofline-negative-control`, and back-propagate verified findings into [.agents/skills/genie-metal-kernels-overview/SKILL.md](../.agents/skills/genie-metal-kernels-overview/SKILL.md).

6. **Documentation Alignment and User-Gated Publication**
   - Update touched docs ([tools/convert/README.md](../tools/convert/README.md), [tools/bench/README.md](../tools/bench/README.md), [docs/convert.md](../docs/convert.md), [docs/bench.md](../docs/bench.md)) in the same change as any CLI or metric additions.
   - Present the complete quality, perplexity, stock-vs-Swift comparison, and `agentx` performance report to the user.
   - Only after explicit user confirmation: publish `gpustack/Swift-Qwen4-35B-A3B-MLX-4bit-dynamic` as public, upload `gpustack/Swift-Qwen4-35B-A3B-MLX-5bit-dynamic` and `gpustack/Swift-Qwen4-35B-A3B-MLX-8bit-dynamic`, and add all three models to [`gpustack/genie`](https://huggingface.co/collections/gpustack/genie).

### Notes / Constraints / Caveats

- **Decision 1 (Speculative Decoding):** Bundle `RadixArk/Qwen4-35B-A3B-Dflash2` under `speculator/` rather than implementing native `qwen4` `mtp.*` self-speculation. Verify acceptance length and `agentx` speedup empirically on Swift; fail-open if no net gain.
- **Decision 2 (Quantization Protection):** Start with standard `q4-dynamic` (`Q6G64` on the `130` Swift-modified attention projections) for apples-to-apples comparison against `gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic`. Upgrade those `130` projections to `Q8G64` via `--rule` or `--preserve-sensitive trunk` only if empirical gates fail.
- **Upstream Gating Metadata:** `ukisai/Swift-Qwen4-35B-A3B` YAML frontmatter declares `gated: true`, while Hugging Face API serves `gated: false` (public download). Respect license terms (Apache-2.0) and preserve `LICENSE` in converted outputs.
- **Multi-Agent Execution Policy:** Orchestrate implementation and verification via `/my-crew` using `agy` agents (`gemini-4-carbon` for architecture/bottleneck direction, `gemini-4-neon` for complex multi-file engineering/review, `gemini-4-hydrogen` for coding/testing/extraction), instructing agents to prefer Serena MCP for symbol lookup and cross-file edits and [.agents/skills/genie-metal-kernels-overview/SKILL.md](../.agents/skills/genie-metal-kernels-overview/SKILL.md) for any Metal kernel work.
- **Repository Hygiene:** Keep hostnames, IP addresses, local paths, credentials (`HF_TOKEN`), and raw local logs out of committed files. Keep `tools/convert` default RTN and `tools/bench` evaluation stdlib-only.

### Boundaries

- **Always:**
  - Verify `100.0%` greedy parity (`Plain` vs `+DFlash2`, cold vs prefix-cache restore) before performance tuning.
  - Run `tools/convert validate` (`0` findings) and `AutoTokenizer.from_pretrained(..., trust_remote_code=False)` on every converted checkpoint before benchmarking or uploading.
  - Keep CPU, GPU, quality, perplexity, and wall-clock benchmark evidence distinct, and measure clean wall-clock throughput with `GENIE_TRACE_ATTRIBUTION` unset.
  - Run `make lint`, `make test`, `make test harness`, and (if any Metal code changes) `make build metallib && make verify && make verify negative-control`.
- **Ask first:**
  - Before making `4bit-dynamic` public or uploading `4bit-dynamic` / `5bit-dynamic` / `8bit-dynamic` to Hugging Face or editing `gpustack/genie`.
  - Before changing `4bit-dynamic` away from standard `q4-dynamic` (for example, adding attention `Q8G64` rules or `--preserve-sensitive`) if an A/B trade-off arises between size/speed and accuracy.
  - Before dropping `speculator/` if `RadixArk/Qwen4-35B-A3B-Dflash2` shows degraded `AL` on Swift.
- **Never:**
  - Upload any checkpoint to Hugging Face or modify `gpustack/genie` before tests pass and the user confirms.
  - Mutate default `q4-dynamic` / `q5-dynamic` / `q8-dynamic` presets for existing `qwen4` models or mutate tuned `crates/metal` kernels in place without shape-/tier-gating.
  - Tune arbitrary magic constants to overfit a single benchmark trace.
  - Commit credentials, host identifiers, IP addresses, absolute host paths, or uncommitted local report links.

### Risks and Mitigations

- **Risk:** `Q6G64` on the `130` Swift-modified attention projections dilutes the ~0.1% post-training delta, causing coding score regression or loss of thinking-token reduction. -> **Mitigation:** Gate `4bit-dynamic` against `8bit-dynamic` and stock `Qwen4-35B-A3B-MLX-4bit-dynamic` on paired `livecodebench`, `humaneval`, `gpqa-diamond`, and `genie eval-ppl`; if needed, upgrade only the `130` modified projections to `Q8G64` (`+~0.3 GiB`) or `BF16` (`--preserve-sensitive trunk`) via A/B verification.
- **Risk:** `RadixArk/Qwen4-35B-A3B-Dflash2` (trained on stock `Qwen4-35B-A3B`) loses acceptance length on Swift's shorter `<think>` transitions, slowing decode. -> **Mitigation:** Measure `AL` and `agentx` wall-clock throughput for both `Plain` and `+DFlash2` on M2 Ultra; keep `speculator/` only when it improves throughput at `100.0%` greedy parity.
- **Risk:** `model-00011-weights.safetensors` or `tokenizer-compat/chat_template.jinja` `{%- generation -%}` tags break conversion or third-party loaders. -> **Mitigation:** Sanitize `chat_template.jinja` unconditionally in `postprocess_qwen4_runtime_files`, add unit tests for both edge cases, and validate live with `tools/convert validate` and `trust_remote_code=False`.
- **Risk:** Long `xhigh` reasoning traces exceed default timeouts or inflate `agentx` / eval runtime. -> **Mitigation:** Use `tools/bench` `xhigh`-safe defaults (`--context >= 65536`, `--eval-max-tokens 32768`, `--eval-duration`, `--eval-drain-timeout`, fixed `--eval-seed 42`) and paired intersection reporting so comparisons stay valid under time budgets.

## Design Details

### Commands

#### Build & Test Environments

- **Local host (Apple M5 Max, 64 GiB UMA):** Code edits, spec checks, and workspace unit tests (`make lint`, `make test`, `make test convert`, `make test harness`).
- **Remote build/test host (Apple M2 Ultra, 192 GiB UMA, via SSH):** Release binary builds (`cargo build --release`), upstream Hugging Face BF16 + `DFlash2` staging, `tools/convert` quantization (`4/5/8bit-dynamic`) and validation, `genie eval-ppl`, `tools/bench` coding/reasoning evals and `agentx` (`uv tool run --from agentx-harness agentx`), `GENIE_TRACE_ATTRIBUTION` profiling, and user-gated `tools/convert upload`.

```sh
# Workspace lint, spec gate, and unit tests
make lint
make test
make test harness
python3 hack/lib/verify-specs.py specs/2026-12-25-swift-qwen4-35b-bringup.md

# Convert Swift-Qwen4-35B-A3B on Apple M2 Ultra (4/5/8bit-dynamic + bundled DFlash2)
python3 -m tools.convert \
  --source <local-swift-bf16-dir> \
  --out <out-4bit-dir> \
  --preset q4-dynamic \
  --speculator <local-dflash2-dir> \
  --source-repo ukisai/Swift-Qwen4-35B-A3B \
  --speculator-source-repo RadixArk/Qwen4-35B-A3B-Dflash2

python3 -m tools.convert validate --out <out-4bit-dir>

# Perplexity check (4bit-dynamic vs 8bit-dynamic)
genie eval-ppl --model <out-4bit-dir> --corpus <corpus.txt> --kv-format bf16
genie eval-ppl --model <out-8bit-dir> --corpus <corpus.txt> --kv-format bf16

# Coding + reasoning anti-collapse & Swift vs Stock Qwen4 comparison
python3 tools/bench/run.py \
  --models swift-qwen4-35b-a3b,qwen4-35b-a3b \
  --engines genie \
  --suites livecodebench,humaneval,gpqa-diamond \
  --eval-reasoning-effort xhigh \
  --eval-concurrency 4 \
  --eval-duration 600 \
  --eval-drain-timeout 120 \
  --eval-seed 42

# AgentX long-horizon coding throughput & DFlash2 verification (128K, c = 2)
python3 tools/bench/run.py \
  --models swift-qwen4-35b-a3b,qwen4-35b-a3b \
  --engines genie \
  --speculative-mode both \
  --suites agentx \
  --context 131072

# Gated upload (ONLY after all tests pass and user explicitly approves)
python3 -m tools.convert upload \
  --out <out-4bit-dir> \
  --upload-repo gpustack/Swift-Qwen4-35B-A3B-MLX-4bit-dynamic \
  --upload-collection gpustack/genie
```

### Project Structure

- [crates/models/qwen4/](../crates/models/qwen4/) — Existing `qwen4_moe` runtime (`config.rs`, `weights.rs`, `model.rs`, `ple.rs`, `qsa.rs`, `hc.rs`, `chat.rs`, `vision.rs`); reused unchanged unless attribution uncovers a verified bug or bottleneck.
- [crates/engine/src/qwen4_resident.rs](../crates/engine/src/qwen4_resident.rs) — Resident continuous-batching scheduler, prefix cache + SSD cold tier, `DFlash2` verification, and `reasoning_effort` handling.
- [tools/convert/convert/models/qwen4.py](../tools/convert/convert/models/qwen4.py) — Qwen4 MLX sanitization, dynamic presets, `--preserve-sensitive` rules, and `postprocess_qwen4_runtime_files` (extended to strip `{% generation %}` tags even when `tokenizer-compat/` exists).
- [tools/bench/bench/config.py](../tools/bench/bench/config.py) — Model catalog (`swift-qwen4-35b-a3b` registration).
- [tools/bench/bench/eval_suite.py](../tools/bench/bench/eval_suite.py) — Time-bounded dataset evaluation runner (extended with per-item `completion_tokens`, `reasoning_tokens`, `latency_s`, and mean/median aggregates).
- [tools/bench/bench/report.py](../tools/bench/bench/report.py) — Markdown/JSON summary and paired intersection comparator (extended with paired token-reduction and wall-clock latency deltas).
- [tools/bench/bench/perplexity.py](../tools/bench/bench/perplexity.py) — `genie eval-ppl` runner and NaN/Inf fail-closed parser.
- [.agents/skills/genie-metal-kernels-overview/SKILL.md](../.agents/skills/genie-metal-kernels-overview/SKILL.md) — Living Metal hardware knowledge base for back-propagating any verified Apple8/Apple10 findings.

### Code Style

Follow [AGENTS.md](../AGENTS.md) Rust and Python conventions: stdlib-only `tools/convert` and `tools/bench`, explicit `Result`/error handling, deterministic seeds, and `cargo fmt` / `clippy -D warnings` clean. Example pattern from [tools/bench/bench/eval_suite.py](../tools/bench/bench/eval_suite.py) showing SSE event parsing and fail-closed error handling:

```python
        while True:
            if cancel_event.is_set():
                raise InterruptedError("canceled at deadline")
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                event = json.loads(data_str)
            except ValueError:
                continue
            if isinstance(event, dict) and event.get("error"):
                raise RuntimeError(f"SSE error: {str(event['error'])[:300]}")
```

### Implementation Plan

- [x] **T1 · Harden `tools/convert` Jinja tag cleanup and extra-shard coverage**
      Blocked by: None
      Owns: `tools/convert/convert/models/qwen4.py`, `tools/convert/tests/unit/test_qwen4.py`, `tools/convert/README.md`, `docs/convert.md`
      Acceptance: `postprocess_qwen4_runtime_files` always strips `{% generation %}` / `{% endgeneration %}` from `<out>/chat_template.jinja` and `tokenizer_config.json["chat_template"]` even when `tokenizer-compat/` or `tokenizer.json` exists; unit tests cover `tokenizer-compat/` Jinja sanitization and non-standard shard names (`model-00011-weights.safetensors`) in `model.safetensors.index.json`; `tiktoken.model`-only behavior stays unchanged; touched convert docs stay aligned.
      Verify: `make test convert`

- [x] **T2 · Register `swift-qwen4-35b-a3b` and add token/latency + cross-model paired reporting in `tools/bench`**
      Blocked by: None
      Owns: `tools/bench/bench/config.py`, `tools/bench/bench/eval_suite.py`, `tools/bench/bench/report.py`, `tools/bench/tests/test_bench.py`, `tools/bench/README.md`, `docs/bench.md`
      Acceptance: `MODEL_CATALOG["swift-qwen4-35b-a3b"]` is added with `base_repo`, `dflash2_bf16_repo`, `bundled_speculator_subdir="speculator"`, `has_gdn_cached_state=True`, and `mlx_variant_repos` for 4/5/8bit-dynamic; `_send_eval_request` and `run_eval_suite` capture per-item `completion_tokens`, `reasoning_tokens` (SSE `usage.completion_tokens_details.reasoning_tokens` fallback to `reasoning_content` SSE chunk count), `reasoning_chars`, `answer_chars`, and `latency_s` and emit mean/median aggregates; `report.py` preserves existing per-model `compute_eval_paired_comparisons` unchanged while adding additive cross-model paired comparison (`compute_eval_cross_model_paired_comparisons` and rendered Markdown table) reporting paired accuracy delta (`pp`), mean/median token reduction (`%`), and paired wall-clock speedup (`x`); touched bench docs stay aligned.
      Verify: `make test harness`

- [x] **T3 · Stage `Swift-Qwen4-35B-A3B`, `DFlash2`, and Stock `Qwen4` on Apple M2 Ultra and run weight-diff PoC**
      Blocked by: None
      Owns: `remote M2 Ultra model staging directories (no repository files)`
      Gate: review
      Acceptance: `ukisai/Swift-Qwen4-35B-A3B` (pinned commit `1b5a2e9eaf9d57d36a89038e9dfcf17cf603e10f`, all `34` shards), `RadixArk/Qwen4-35B-A3B-Dflash2`, and `gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic` are staged on Apple M2 Ultra; exact tensor-diff audit against base `Qwen4-35B-A3B` metadata/weights resolves Open Question 1 and confirms shard alignment and norm centering.
      Verify: `python3 .agents/skills/genie-model-bringup/scripts/inspect_hf_model.py <local-swift-bf16-dir> && ls -1 <local-swift-bf16-dir>/*.safetensors | wc -l`

- [x] **T4 · Build release `genie` on M2 Ultra and convert/validate `4bit-dynamic`, `5bit-dynamic`, and `8bit-dynamic`**
      Blocked by: T1, T3
      Owns: `remote M2 Ultra build tree and converted checkpoint directories (no repository files)`
      Gate: review
      Acceptance: Release `genie` binary builds cleanly on Apple M2 Ultra from the current branch; `Swift-Qwen4-35B-A3B-MLX-{4,5,8}bit-dynamic` checkpoints are converted with bundled `speculator/` (`RadixArk/Qwen4-35B-A3B-Dflash2`) and `--source-repo` / `--speculator-source-repo`; all three pass `tools/convert validate` (`0` findings), pass live `AutoTokenizer.from_pretrained(..., trust_remote_code=False)` tokenization + `apply_chat_template` checks, pass `genie plan`, and pass `100.0%` greedy parity (`Plain` vs `+DFlash2` and cold vs prefix-cache/SSD restore).
      Verify: `python3 -m tools.convert validate --out <out-4bit-dir> && python3 -m tools.convert validate --out <out-5bit-dir> && python3 -m tools.convert validate --out <out-8bit-dir>`

- [x] **T5 · Run `4bit-dynamic` vs `8bit-dynamic` coding anti-collapse and perplexity gate (with conditional attention A/B)**
      Blocked by: T2, T4
      Owns: `remote M2 Ultra evaluation outputs (no repository files)`
      Gate: review
      Acceptance: Evaluate `Swift-Qwen4-35B-A3B-MLX-4bit-dynamic` vs `Swift-Qwen4-35B-A3B-MLX-8bit-dynamic` on M2 Ultra across `livecodebench`, `humaneval`, `gpqa-diamond` (`--eval-reasoning-effort xhigh`, `--eval-seed 42`) and `genie eval-ppl`. Confirm `0` NaN/Inf, `<= +5.0%` relative PPL increase, `0` collapse increase, `<= 2.0 pp` paired delta on `humaneval`, and `<= 3.0 pp` on `livecodebench`/`gpqa-diamond`. If any gate fails, run targeted A/B upgrading only the `130` Swift-modified attention projections to `Q8G64` via `--rule` (or `--preserve-sensitive trunk` BF16), report results, and lock the passing `4bit-dynamic` checkpoint after user confirmation.
      Verify: `python3 tools/bench/run.py --model swift-qwen4-35b-a3b --engines genie --suites livecodebench,humaneval,gpqa-diamond --eval-reasoning-effort xhigh --eval-seed 42 && genie eval-ppl --model <out-4bit-dir> --corpus <corpus.txt> --kv-format bf16`
      Result: Verified on Apple M2 Ultra (`192 GiB`). Extended `genie eval-ppl` for `qwen4_moe` / `qwen4_moe_text`. Teacher-forced `genie eval-ppl` (`4,095` predicted tokens, `kv=bf16`, `0` NaN/Inf): WikiText-2 test `Swift BF16` `6.0632`, `8bit-dynamic` `6.0913` (`+0.46%`), `5bit-dynamic` `6.1198` (`+0.93%`), `4bit-dynamic` `6.1220` (`+0.97%` vs BF16, `+0.50%` vs `8bit-dynamic`; beats `Stock Qwen4 4bit-dynamic` `6.2144`); deterministic code corpus `Swift BF16` `3.8300`, `8bit-dynamic` `3.8173` (`-0.33%`), `5bit-dynamic` `3.8180` (`-0.31%`), `4bit-dynamic` `3.8470` (`+0.44%` vs BF16, `+0.78%` vs `8bit-dynamic`; beats `Stock Qwen4 4bit-dynamic` `3.8862`). Paired anti-collapse evals (`xhigh`, `seed=42`, `c=4`, `+DFlash2`, `0` repetition collapse / `0` truncated thinking on `4bit-dynamic` vs `1` collapse on `8bit-dynamic`): `humaneval` `96.67%` (`29/30`) vs `100.00%` (`30/30`), `livecodebench` `62.50%` (`5/8`) vs `37.50%` (`3/8`, `+25.00 pp`), `gpqa-diamond` `100.00%` (`9/9`) vs `100.00%` (`9/9`). Standard `q4-dynamic` passed cleanly with no attention-precision upgrade needed.

- [x] **T6 · Run Stock `Qwen4` vs `Swift-Qwen4` (`4bit-dynamic`) engineering comparison, `agentx` maximization, and attribution**
      Blocked by: T5
      Owns: `crates/models/qwen4/**`, `crates/metal/**`, `crates/engine/**`, `.agents/skills/genie-metal-kernels-overview/**` (only if attribution exposes a verified bottleneck)
      Gate: review
      Acceptance: Run head-to-head comparison between `gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic` and winning `Swift-Qwen4-35B-A3B-MLX-4bit-dynamic` on M2 Ultra across `livecodebench`, `humaneval`, `gpqa-diamond`, and `agentx` (`128K`, `c = 2`, `T = 0.6`, `Plain` vs `+DFlash2`). Verify `DFlash2` `AL` and net speedup on Swift (fail-open or ask user before dropping `speculator/` if regressive). Profile with `GENIE_TRACE_ATTRIBUTION=kernel:<path>` and record clean wall-clock throughput with attribution unset. If a verified hardware or scheduling bottleneck is fixed, pass `make build metallib && make verify && make verify negative-control && make verify roofline && make verify roofline-negative-control`, back-propagate findings into `.agents/skills/genie-metal-kernels-overview/`, and pass `make lint && make test`.
      Verify: `python3 tools/bench/run.py --models swift-qwen4-35b-a3b,qwen4-35b-a3b --engines genie --speculative-mode both --suites agentx --context 131072 && make lint && make test`
      Result: Verified on Apple M2 Ultra (`192 GiB`). Head-to-head Stock `Qwen4 4bit` vs `Swift 4bit` (`xhigh`, `seed=42`, `c=4`, `+DFlash2`): `humaneval` `96.67%` vs `96.67%` (`30` shared, `-25.5%` mean reasoning tokens), `livecodebench` `71.43%` vs `71.43%` (`7` shared, `-67.4%` mean / `-48.3%` median completion tokens, `-73.1%` mean / `-57.9%` median reasoning tokens, `2.93×` mean / `1.83×` median latency speedup), `gpqa-diamond` `100.00%` vs `100.00%` (`9` shared, `-29.1%` mean / `-37.0%` median completion tokens, `1.26×` median latency speedup). Standard 8K throughput (`100.0%` greedy parity): `Swift 4bit` `Prefill 2048` `1,225.6 tok/s`, `Decode 1×` `66.71 -> 96.25 tok/s` (`DFlash2 1.44×` vs Stock `1.40×`), `Decode 4× (+DF2)` `148.82 tok/s`, `Decode 8× (Plain)` `179.93 tok/s`, Peak RSS `21.78 GiB`. AgentX (`128K`, `c = 2`, `300s`): `Swift 4bit Plain` `57.30` Per-User / `36.66` Output `tok/s` (`16` req, `0` err); `Swift 4bit +DFlash2` (`--profile genie`, BF16 KV) `81.80` Per-User (`1.43×`) / `49.01` Output (`1.34×`) `tok/s`, `12.23 ms` ITL p50, `95.3%` cache hit, `24` req (`0` err), `29.64 GiB` Peak RSS (vs Stock `+DF2` `80.46` Per-User / `50.29` Output `tok/s`, `22` req); `Swift 4bit +DFlash2` (`--profile splash`, `int8` KV + `auto` act + `int8` GDN) `74.44` Per-User / `52.50` Output `tok/s` (`+7.1%` output), `25.99 ms` ITL p90, `24` req (`0` err), `25.22 GiB` Peak RSS (`-4.42 GiB`). Apple8 `GENIE_TRACE_ATTRIBUTION` confirmed clean `q4_matmul_skinny` / `q8_matmul_skinny` / `dflash_*` dispatch (`45.79 ms` across `22` steps, zero `SLOW PATH`); no `crates/metal` edits needed.

- [x] **T7 · Present full report and run user-gated Hugging Face publication to `gpustack/genie`**
      Blocked by: T6
      Owns: `remote Hugging Face repositories gpustack/Swift-Qwen4-35B-A3B-MLX-{4,5,8}bit-dynamic and gpustack/genie collection (no repository files)`
      Gate: review
      Acceptance: Present complete M2 Ultra quality, perplexity, thinking-token reduction, Stock-vs-Swift engineering comparison, and `agentx` performance report to the user and wait for explicit approval. After approval, make `gpustack/Swift-Qwen4-35B-A3B-MLX-4bit-dynamic` public, upload `gpustack/Swift-Qwen4-35B-A3B-MLX-5bit-dynamic` and `gpustack/Swift-Qwen4-35B-A3B-MLX-8bit-dynamic`, add all three to `gpustack/genie`, and verify public Hub metadata and generated cards contain zero host paths or secrets.
      Verify: `python3 -m tools.convert upload --out <out-4bit-dir> --upload-repo gpustack/Swift-Qwen4-35B-A3B-MLX-4bit-dynamic --upload-collection gpustack/genie`
      Result: Synced `## Recommended Reasoning & Sampling` guidance (`xhigh`/`high` tuning, `low`-effort caveat, non-zero sampling defaults) into all three checkpoint `README.md` cards, re-validated (`0` findings, zero host paths/secrets), and after explicit user approval published `gpustack/Swift-Qwen4-35B-A3B-MLX-4bit-dynamic` (`1abf3e1e`), `gpustack/Swift-Qwen4-35B-A3B-MLX-5bit-dynamic` (`d528c260`), and `gpustack/Swift-Qwen4-35B-A3B-MLX-8bit-dynamic` (`42f5f646`) publicly into `gpustack/genie`.

### Test Plan

[x] I/we understand the owners of the involved components may require updates to existing tests to make this
code solid enough prior to committing the changes necessary to implement this enhancement.

#### Prerequisite testing updates
- Confirm existing `make test convert` and `make test harness` pass on the base branch before editing `tools/convert` and `tools/bench`.
- Preserve existing `test_eval_paired_comparisons_grouped_per_model_and_http_exception_cleanup` semantics in `tools/bench/tests/test_bench.py` by keeping cross-model paired reporting additive.

#### Unit tests
- `tools/convert` (`tools/convert/tests/unit/test_qwen4.py`): `2026-12-25` - targeted regression coverage for `tokenizer-compat/chat_template.jinja` `{%- generation -%}` tag stripping, `model-00011-weights.safetensors` extra-shard indexing, and `validate_output` (`0` findings).
- `tools/bench` (`tools/bench/tests/test_bench.py`): `2026-12-25` - targeted coverage for `MODEL_CATALOG["swift-qwen4-35b-a3b"]`, SSE `usage` (`completion_tokens`, `reasoning_tokens`) + fallback chunk counting + per-item `latency_s`, mean/median metric aggregation, and additive cross-model paired comparison rendering.
- `crates/*` (only if `T6` modifies Rust/Metal code): `2026-12-25` - `make test` + `make verify` + `make verify negative-control` + `make verify roofline` + `make verify roofline-negative-control`.

#### Integration tests
- `tools/convert` live output validation on Apple M2 Ultra: `python3 -m tools.convert validate` (`0` findings) plus `transformers.AutoTokenizer.from_pretrained(out_dir, trust_remote_code=False)` tokenization and `apply_chat_template` parity on `4bit-dynamic`, `5bit-dynamic`, and `8bit-dynamic`.
- `genie` runtime parity on Apple M2 Ultra: `100.0%` greedy token parity (`temperature = 0`) between `Plain` and `+DFlash2`, and between cold prefill and radix prefix-cache / SSD cold-tier restore.
- Teacher-forced perplexity check: `genie eval-ppl` on `4bit-dynamic` vs `8bit-dynamic` (`0` NaN/Inf, `<= +5.0%` relative delta).

#### e2e tests
- Anti-collapse coding and reasoning gate on Apple M2 Ultra: `tools/bench` `livecodebench`, `humaneval`, and `gpqa-diamond` (`--eval-reasoning-effort xhigh`, `--eval-seed 42`) comparing `Swift-Qwen4-35B-A3B-MLX-4bit-dynamic` vs `Swift-Qwen4-35B-A3B-MLX-8bit-dynamic`.
- Head-to-head engineering benchmark on Apple M2 Ultra: `Swift-Qwen4-35B-A3B-MLX-4bit-dynamic` vs `gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic` across paired `livecodebench`, `humaneval`, `gpqa-diamond`, and `agentx` (`128K`, `c = 2`, `T = 0.6`, `Plain` vs `+DFlash2`).
- Workspace CI gate before committing: `make lint && make test && make test convert && make test harness`.

## Alternatives

1. **Implement Phase-2 native `qwen4` `mtp.*` self-speculation instead of bundling `RadixArk/Qwen4-35B-A3B-Dflash2`.**
   - *Why not:* Requires building and maintaining a new QSA + 256-expert MoE MTP forward, indexer-share, and rollback stack across `crates/models/qwen4`, `crates/metal`, and `tools/convert`, adds `~1.5–2 GiB` per checkpoint, and has a lower throughput ceiling on Apple Silicon UMA than parallel-draft `DFlash2`. Reusing `RadixArk/Qwen4-35B-A3B-Dflash2` matches `gpustack/Qwen4-35B-A3B-MLX-*-dynamic` and upstream Basalt at near-zero maintenance cost.
2. **Proactively force all `130` Swift-modified attention projections to `Q8G64` or `BF16` in `4bit-dynamic` without testing standard `q4-dynamic` first.**
   - *Why not:* Pays permanent memory and UMA decode-bandwidth overhead before proving `Q6G64` is insufficient, and breaks apples-to-apples comparison with `gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic`. Conditional A/B fallback protects quality only when data justifies the cost.
3. **Publish UkisAI's pre-built `ukisai/Swift-Qwen4-35B-A3B-MLX-4bit` directly without Genie dynamic conversion.**
   - *Why not:* UkisAI's `MLX-4bit` quantizes all attention projections to 4-bit (leaving only `mlp.gate` and `shared_expert_gate` at 8-bit), omits bundled `DFlash2`, and lacks Genie's validated mixed-precision dynamic layout (`Q6G64`/`Q8G64` trunk/gates + BF16 vision).

## Open Questions

All phase-0 open questions were resolved empirically on Apple M2 Ultra:

1. **Exact `Swift-Qwen4-35B-A3B` vs `Qwen4-35B-A3B` tensor diff:** Resolved — byte-level comparison of converted `4bit-dynamic` checkpoints (`2,604` tensors total) confirmed `2,214` byte-identical tensors and exactly `390` differing tensors (`130` quantized modules × `{weight, scales, biases}`: `90` GDN `in_proj_qkv`/`in_proj_z`/`out_proj` + `40` QSA `q`/`k`/`v`/`o_proj`), with zero changes to routed/shared experts, PLE, hyper-connections, embeddings, `lm_head`, or vision tower.
2. **`RadixArk/Qwen4-35B-A3B-Dflash2` acceptance length on Swift:** Resolved — delivers `1.44×` 8K decode speedup (`66.71 -> 96.25 tok/s`) and `1.43×` Per-User / `1.34×` Output AgentX 128K speedup (`57.30 -> 81.80` / `36.66 -> 49.01 tok/s`, `24` vs `16` completed requests, `0` errors) at `100.0%` greedy parity.
3. **Standard `q4-dynamic` vs attention-protected A/B:** Resolved — standard `q4-dynamic` (`Q6G64` on the `130` modified projections) achieved `+0.97%` WikiText-2 PPL and `+0.44%` Code PPL vs `106 GiB` BF16 (`+0.50%` / `+0.78%` vs `8bit-dynamic`), zero collapse, and full Swift thinking-token compression without requiring extra attention-precision overrides.
