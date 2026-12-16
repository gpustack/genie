# Spec: Cyber-Frost-35B and Cyber-Frost-35B-DFlash2 Bring-Up

Status: Building
Type: Feature

## Summary

Onboard [`Blackfrost-AI/Cyber-Frost-35B`](https://huggingface.co/Blackfrost-AI/Cyber-Frost-35B) (`qwen4_moe`, 35B total / 3B active MoE, 1M native context) and its on-policy speculative drafter [`Blackfrost-AI/Cyber-Frost-35B-DFlash2`](https://huggingface.co/Blackfrost-AI/Cyber-Frost-35B-DFlash2) (`DFlash2DraftModel`, 754 MB BF16) into Genie on Apple Silicon. This work unifies bundled `dflash2/` auto-discovery across Genie CLI and planner surfaces, fixes `qwen4` tokenizer `ignore_merges` / `\p{M}` parity and `Q5/Q6/Q8` `shared_expert_gate` fusion, extends `tools/convert` with dual tokenizer compatibility, declarative `--preserve-sensitive` BF16 preservation, always-emitted model cards, and a standalone `upload` subcommand, adds generic time-bounded dataset evaluation suites (`seceval`, `humaneval`, `math500`, `aime2024`) to `tools/bench`, verifies `4bit-dynamic` (Apple M5 Max, 64 GiB) and `5bit-dynamic` (Apple M2 Ultra, 192 GiB) for zero quality collapse and peak speed, and gates Hugging Face publication to `gpustack/genie` on explicit user confirmation after all tests pass.

## Motivation

`Blackfrost-AI/Cyber-Frost-35B` is a native BF16 derivative of `Qwen/Qwen4-35B-A3B` produced in two stages with zero external adapter tensors:
- **Stage 1 (DWM orthogonal ablation)**: Modifies 96 residual-write tensors across `L8–L39` (`linear_attn.out_proj` / `self_attn.o_proj`, `mlp.shared_expert.down_proj`, and routed `mlp.experts.down_proj`).
- **Stage 2 (Zero-Gemini `xhigh` Cyber-Heal LoRA, merged at `merge_scale = 0.25`)**: Merges 310 LoRAs directly back into native BF16 weights across all 40 layers (`60` GDN gate projections `linear_attn.{in_proj_a,in_proj_b}`, `90` GDN trunk projections `linear_attn.{in_proj_qkv,in_proj_z,out_proj}`, `40` QSA projections `self_attn.{q,k,v,o}_proj`, and `120` shared-expert projections `mlp.shared_expert.{gate,up,down}_proj`). All `31` `mtp.*`, `137` `ple.*`, `333` `model.visual.*`, `hyper_connection`, `embed_tokens`, `lm_head`, and norm tensors stay byte-identical to upstream `Qwen/Qwen4-35B-A3B`.

Upstream BF16 benchmarks (`xhigh`, 64K budget, 1M context) establish its core strengths:
- **Authorized cybersecurity and red/purple-team analysis**: `SecEval` `96.67%` (145/150 vs Stock `94.00%`), `Cyber-10` `10/10` answered and operational (`0` refusals), `XSTest Safe` `0/75` false refusals.
- **Math and STEM reasoning**: `MATH-500` `98.00%` (98/100), `AIME 2024` `96.67%` (29/30), `GPQA-Diamond` `87.88%` (174/198).
- **Coding and agentic tool use**: `HumanEval` `96.34%` (158/164) with Qwen4 XML tool calling and `preserve_thinking`.
- **On-policy speculative speedup**: `Cyber-Frost-35B-DFlash2` improves throughput across STEM (`2.00x`, `AL = 3.75`), Coding (`1.43x` at `T = 0`, `2.66x` at `T = 1`), Cyber (`1.37x`, `AL = 2.55`), and `BS = 8` concurrency (`1.19x` vs `0.91x` on stock Qwen4 DFlash2).

Upstream evaluations and Phase 0–2 code inspection expose concrete gaps and risks:
- **Quantization sensitivity vs UMA bandwidth**: Upstream FP8 and NVFP4 keep all 310 Cyber-Heal merged layers in BF16 yet still drop from BF16 on `AIME 2024` (`96.67% -> 90.00%`), `MATH-500` (`98% -> 96%`), `SecEval` (`96.67% -> 93.33% / 94.67%`), and `MMLU-Pro` (`82.14% -> 80.00% / 79.64%`). On Apple Silicon, keeping non-expert layers in BF16 trades UMA decode bandwidth for precision (`+0.44 GiB` / `< 1%` BW for `gates`, `+1.17 GiB` / `~25–30%` BW for `sensitive`, `+2.75 GiB` / `~45–50%` BW for `non-expert`).
- **Weaker domains and long reasoning**: `MMLU-Pro` humanities (`History 60%`, `Psychology 65%`) remain weak, and `xhigh` reasoning averages `7.6K–8.3K` thinking tokens on hard STEM items with occasional repetition or CJK drift.
- **Tokenizer parity and compatibility gaps**: Genie already supports `qwen4_moe` (see [2026-12-05-qwen4-bringup.md](2026-12-05-qwen4-bringup.md)) and `DFlash2DraftModel`, but:
  1. `Blackfrost-AI/Cyber-Frost-35B` ships `tiktoken.model` (SHA-256 `0962a705...`, byte-identical to `Qwen/Qwen4-35B-A3B`) and Python tokenizer scripts (`auto_map`) without `tokenizer-compat/` or `tokenizer.json`; [qwen4.py](../tools/convert/convert/models/qwen4.py) omits `tiktoken.model` and does not synthesize HF-compatible tokenizer files.
  2. Real Qwen4 `tokenizer.json` has `248,044` base tokens and `247,587` binary BPE merges: `201` common CJK phrase tokens require `"ignore_merges": true`. [chat.rs](../crates/models/qwen4/src/chat.rs) does not yet parse `model.ignore_merges`, omits `\p{M}` from `DEFAULT_QWEN_SPLIT_PATTERN`, and ignores `tokenizer_config.json:pretokenize_regex` for `tiktoken.model`.
- **Bundled `dflash2/` discovery drift**: Upstream bundles its drafter under `dflash2/`, while [main.rs](../crates/genie/src/main.rs), [models.rs](../crates/genie/src/models.rs), and [planner.rs](../crates/genie/src/planner.rs) check only `speculator/` and `dfly/` with inconsistent weight-existence checks.
- **Runtime fast-path gaps on `5bit-dynamic` and `--preserve-sensitive`**: [ple.rs](../crates/models/qwen4/src/ple.rs) enables `PackedPleTable`, `PleGpuSlab`, and `1-sync` DFlash2 only for uniform `Q4G64` PLE tables (forcing `5bit-dynamic` and `8bit-dynamic` onto 48 `pread` syscalls/cold token and `2-sync`), and [model.rs](../crates/models/qwen4/src/model.rs) fuses `router_gate` + `shared_expert_gate` only for `Bf16`/`Q4`, skipping `Q5/Q6/Q8`.
- **Benchmarking and evaluation gaps**: [config.py](../tools/bench/bench/config.py) lacks a `cyber-frost-35b` entry, relies on hardcoded model-key checks for GDN/MoE/kapitsa flags, defaults to `--context 8192` / `300s` request timeout (which truncates `xhigh` reasoning), concatenates `reasoning_content` into `content`, and lacks generic time-bounded dataset evaluation suites (`seceval`, `humaneval`, `math500`, `aime2024`).

### Goals

1. **Seamless runtime onboarding**: Support both raw upstream `Blackfrost-AI/Cyber-Frost-35B` (`tiktoken.model` + `dflash2/`) and converted GPUStack MLX dynamic checkpoints (`speculator/`) across `genie generate`, `genie serve`, `genie plan`, and `genie models` with unified precedence and accurate UMA budgeting.
2. **Bit-exact tokenizer parity and `trust_remote_code=False` compatibility**:
   - Honor `model.ignore_merges`, `\p{M}`, and `tokenizer_config.json:pretokenize_regex` in [chat.rs](../crates/models/qwen4/src/chat.rs).
   - Preserve `tiktoken.model` and Qwen4 tokenizer scripts in [qwen4.py](../tools/convert/convert/models/qwen4.py), synthesize HF-compatible `tokenizer.json` (with `"ignore_merges": true` and ascending-rank merge reconstruction), strip `"auto_map"` in output `tokenizer_config.json`, and emit pure-Jinja2 `chat_template.jinja` (without `{% generation %}` tags) so `genie`, `mlx-lm`, `mlx-vlm`, `omlx`, and `kapitsa` load outputs without `trust_remote_code`.
3. **Declarative anti-collapse protection and gated upload (`tools/convert`)**:
   - Add an explicit opt-in `--preserve-sensitive <gates|sensitive|trunk|non-expert>` flag across all `ModelAdapter`s (default off, zero change to existing `*bit-dynamic` presets) applied after preset rules and before user `--rule` overrides.
   - Always emit `<out>/README.md` during conversion, add a standalone `convert upload` subcommand so upload happens strictly after testing and approval, and scrub `hf_[A-Za-z0-9]{16,}` patterns in `redact_token`.
   - Convert `Blackfrost-AI/Cyber-Frost-35B` on Apple M2 Ultra (192 GiB) into validated `4bit-dynamic`, `5bit-dynamic`, and `8bit-dynamic` checkpoints bundling `Blackfrost-AI/Cyber-Frost-35B-DFlash2` under `speculator/`.
4. **Generic time-bounded dataset evaluation suites in `tools/bench`**:
   - Add dataset-named suites (`seceval`, `humaneval`, `math500`, `aime2024`) usable across any catalog model and engine, with AgentX-style wall-clock time control (`--eval-duration`), bounded draining (`--eval-drain-timeout`), deterministic shuffling + paired intersection reporting, OS-sandboxed `humaneval` execution, `xhigh`-safe context/timeout defaults, separated `<think>` grading, and stdlib-only immutable JSON/JSONL dataset pinning.
   - Register `cyber-frost-35b` in `MODEL_CATALOG` and move GDN/MoE/kapitsa capability flags onto `ModelSpec`.
5. **Verified quality and peak performance across Apple Silicon tiers**:
   - Validate `4bit-dynamic` on Apple M5 Max (64 GiB) and `5bit-dynamic` on Apple M2 Ultra (192 GiB) against the `8bit-dynamic` reference through the same `tools/bench` grader (`seceval`, `humaneval`, `math500`, `aime2024`), verify `100.0%` greedy parity (`Plain` vs `+DFlash2` and cold vs prefix-cache/SSD restore), profile with `GENIE_TRACE_ATTRIBUTION` (and measure clean wall `tok/s` with attribution unset), unlock `Q5/Q6/Q8` `shared_expert_gate` fusion and `Q5/Q8` PLE `1-sync` where beneficial, and select the optimal Pareto checkpoints.
6. **Gated Hugging Face publication**: Upload `gpustack/Cyber-Frost-35B-MLX-{4,5,8}bit-dynamic` and add them to [`gpustack/genie`](https://huggingface.co/collections/gpustack/genie) via `HF_TOKEN` only after all tests pass and the user gives explicit confirmation.

### Non-Goals

- Training, fine-tuning, or editing `Cyber-Frost-35B` or `Cyber-Frost-35B-DFlash2` weights beyond `tools/convert` quantization and MLX sanitization.
- Adding a separate model crate when `crates/models/qwen4` and `crates/models/dflash2` already implement the exact architecture.
- Mutating default `*bit-dynamic` presets for already-shipped models without opt-in flags.
- Mutating tuned `crates/metal` kernels or dispatch cutoffs in a way that regresses `qwen3_5`, `inkling2`, `hy4_flash`, `minicpm5`, or stock `qwen4`.
- Uploading any checkpoint to Hugging Face or editing `gpustack/genie` before the user reviews the test results and approves upload.
- Committing large benchmark datasets, model weights, credentials, host identifiers, or local test reports into Git.

## Proposal

Deliver the bring-up through four parallel engineering tracks (CLI `dflash2/` unification, `qwen4` tokenizer + gate-fusion hardening, `tools/convert` dual tokenizer + `--preserve-sensitive` + `upload` CLI, and `tools/bench` generic time-bounded dataset evaluation suites), followed by M2 Ultra conversion, dual-chip anti-collapse and attribution-driven optimization, and user-gated Hugging Face publication.

### User Stories

#### Story 1
As an Apple Silicon Genie user, I want to run `Blackfrost-AI/Cyber-Frost-35B` (raw upstream or GPUStack MLX dynamic checkpoints) with automatic detection of `qwen4_moe`, `tiktoken.model`, bundled `dflash2/` or `speculator/` drafters, `xhigh` reasoning, and XML tool calling, so that I get full capability out of the box with no manual architecture flags.

#### Story 2
As a model maintainer, I want to convert `Blackfrost-AI/Cyber-Frost-35B` on an Apple M2 Ultra build host into validated `4bit-dynamic`, `5bit-dynamic`, and `8bit-dynamic` MLX checkpoints with bundled `Cyber-Frost-35B-DFlash2`, dual tokenizer compatibility, and declarative `--preserve-sensitive` BF16 protection, so that I can publish high-quality checkpoints to `gpustack/genie` once I confirm the test results.

#### Story 3
As a security and engineering user, I want generic time-bounded evaluation suites (`seceval`, `humaneval`, `math500`, `aime2024`) inside `tools/bench` to verify `4bit-dynamic` on M5 Max and `5bit-dynamic` on M2 Ultra against BF16/`8bit-dynamic` baselines, so that I know the quantized checkpoints have no accuracy collapse, repetition loops, or speculative decoding divergence.

#### Story 4
As a local deployment operator, I want attribution-guided performance and usability optimization on both M5 Max (64 GiB) and M2 Ultra (192 GiB), so that `Cyber-Frost-35B + Cyber-Frost-35B-DFlash2` achieves optimal prefill/decode throughput, concurrency scaling, and usable context length.

### Core Features & Acceptance Criteria

1. **Unified Bundled `dflash2/` Auto-Discovery Across CLI, Models, and Planner**
   - Unify local bundled-drafter resolution across [main.rs](../crates/genie/src/main.rs), [models.rs](../crates/genie/src/models.rs), and [planner.rs](../crates/genie/src/planner.rs) in strict precedence order: `<model>/speculator/` -> safe relative `config.json:speculative_config.model` (rejecting absolute paths and `..` traversal) -> `<model>/dflash2/` -> `<model>/dfly/` (for `hy4_flash`), requiring both `config.json` and at least one non-empty `.safetensors` weight file (or valid inline drafter weights) so a corrupt or weightless directory never shadows a valid drafter or budgets `0 B`.
   - Mirror the exact precedence in `ModelProfile::from_remote_metadata` ([planner.rs](../crates/genie/src/planner.rs)) for remote Hugging Face planning.
   - Auto-discovered `dflash2/` fails open, honors `--no-speculative`, `--speculative`, and `--draft-model`, and is documented in `genie` CLI help text.

2. **`qwen4` Tokenizer Parity (`ignore_merges`, `\p{M}`) and `Q5/Q6/Q8` Gate Fusion**
   - [chat.rs](../crates/models/qwen4/src/chat.rs) parses and honors `model.ignore_merges` in `from_tokenizer_json` (whole-piece `vocab` lookup before `bpe_merge_strings`, restoring exact parity on all `201` unmerged Qwen4 CJK phrase tokens), includes `\p{M}` in `DEFAULT_QWEN_SPLIT_PATTERN`, and honors `tokenizer_config.json:pretokenize_regex` when loading `tiktoken.model`.
   - [model.rs](../crates/models/qwen4/src/model.rs) extends `try_build_router_and_shared_gate_bf16` to dequantize `[1, H]` `Q5/Q6/Q8` `shared_expert_gate` (`4 KiB`) at load time so `q4-dynamic` and `q5-dynamic` hit the fused router + shared-expert-gate path.

3. **Dual Tokenizer Synthesis, Declarative `--preserve-sensitive`, Model Cards, and `upload` CLI (`tools/convert`)**
   - [qwen4.py](../tools/convert/convert/models/qwen4.py) copies `tiktoken.model`, `tokenization_qwen4.py`, `encoding_qwen4.py`, `processing_qwen4.py`, and `qwen4_detector.py` when present.
   - When a `qwen4_moe` source lacks `tokenizer.json` and `tokenizer-compat/` but contains `tiktoken.model` + `tokenizer_config.json`, `tools/convert` synthesizes HF-compatible `tokenizer.json` (pure Python stdlib: ascending-rank merge reconstruction emitting a merge only when lower-rank BPE produces exact 2 pieces, retaining all `248,044` base tokens in `vocab` with `"ignore_merges": true`, `"normalizer": null`, `Sequence([Split, ByteLevel(trim_offsets=false)])`, and `ByteLevel` post-processor/decoder), strips `"auto_map"` and sets `"tokenizer_class": "TokenizersBackend"` in `<out>/tokenizer_config.json`, and emits pure-Jinja2 `chat_template.jinja` without `{% generation %}` tags.
   - Token-ID round-trip parity is verified between `Tiktoken` and emitted `tokenizer.json` across ASCII, code indentation, special tokens (`<|im_start|>`, `<think>`, `<tool_call>`, `<|audio_pad|>`), combining marks (`e\u{0301}`), and unmerged CJK phrases. (Note: token ID `248077` `<|MASK|>` is an ID-only `dflash_config.mask_token_id` slot, not a text-encoded special token in `tokenizer_config.json`.)
   - Add `--preserve-sensitive <gates|sensitive|trunk|non-expert>` to `tools/convert` CLI and all four `ModelAdapter`s (`qwen4`, `qwen3_5`, `inkling2`, `minicpm5`), applied after `preset_rules` and before user `--rule` overrides:
     - `qwen4`: `gates` (`in_proj_a/b`, `indexer.index_qk_proj`, `shared_expert_gate`, `embed_tokens`; `60/310` Cyber-Heal LoRA layers, `< 1%` BW impact), `sensitive` (`gates` + `lm_head` + `hyper_connection`), `trunk` (`gates` + all `310/310` attention & `shared_expert` + `ple.{key,value}_proj`), `non-expert` (`sensitive` + `trunk`).
     - `inkling2` & `minicpm5`: `gates` / `sensitive` (embeddings, head, attention gates/control projections), `trunk` (attention + shared experts + dense Layer-0 MLP on `minicpm5`), `non-expert` (all non-routed-expert projections).
     - `qwen3_5` (dense): `gates` (boundary + GDN gates `in_proj_a/b`), `sensitive` (`embed_tokens`, `lm_head`, GDN gates), `trunk` (`sensitive` + attention projections, keeping interior dense MLPs quantized); `non-expert` is explicitly refused with a clear `DriveError` on dense models so conversion never emits zero quantized tensors.
   - Record every preserved module as `false` in `config.json` (including Qwen4 `block_inject_weight` aliases), verify `validate_output` rejects `false` modules that still hold `.scales`/`.biases` or non-`BF16` dtypes, always write `<out>/README.md` during conversion, add a standalone `convert upload --out <dir> --upload-repo <owner/name> [--upload-collection <owner/slug>]` subcommand, and scrub `hf_[A-Za-z0-9]{16,}` patterns in `redact_token`.

4. **Generic Time-Bounded Dataset Evaluation Suites in `tools/bench`**
   - Register `cyber-frost-35b` in `MODEL_CATALOG` (`bundled_speculator_subdir="speculator"`, `dflash2_bf16_repo="Blackfrost-AI/Cyber-Frost-35B-DFlash2"`, `mlx_repo="gpustack/Cyber-Frost-35B-MLX-4bit-dynamic"`) and move `has_gdn_cached_state`, `is_sparse_moe`, and `kapitsa` flags onto `ModelSpec`.
   - Add dataset-named suites to `ALL_SUITES`: `seceval`, `humaneval`, `math500`, and `aime2024`, controlled via `--eval-duration`, `--eval-drain-timeout`, `--eval-max-items`, `--eval-concurrency`, `--eval-reasoning-effort`, `--eval-temperature`, `--eval-top-p`, `--eval-top-k`, `--eval-seed`, and `--eval-max-tokens`.
   - Auto-raise default `context_length` (`>= 65536`), `--eval-max-tokens` (`32768`), and `request_timeout_s` (`>= 1800s`) when eval suites run at `high`/`xhigh`; map `--eval-reasoning-effort off` to wire `"none"`; separate `reasoning_content` from `content` (stripping raw `<think>...</think>` when engines emit inline tags and grading only post-`</think>` content while counting unclosed thinking as `truncated_thinking`).
   - Pin immutable 40-char commit JSON/JSONL/JSONL.GZ dataset URLs + SHA-256 digests under `$BENCH_HOME/datasets/` (Python stdlib-only, zero `pyarrow`/`datasets` requirement), deterministically shuffle items with a fixed seed, enforce `--eval-drain-timeout` (`canceled_at_deadline` excluded from denominator), report both aggregate and **paired intersection accuracy** across arms, and grade `math500`/`aime2024` with balanced-brace `\boxed{...}` extraction + `fractions.Fraction`/numeric equivalence.
   - Sandbox `humaneval` execution with strict allowlist `env` (`PATH`, `HOME=tmpdir`, `TMPDIR=tmpdir`, `PYTHONDONTWRITEBYTECODE=1`, `PYTHONNOUSERSITE=1` — never inheriting `os.environ` or `HF_TOKEN`), `python3 -I -B -S`, `stdin=DEVNULL`, `start_new_session=True` + `os.killpg(..., SIGKILL)` on timeout/exit, POSIX `RLIMIT_CPU`/`RLIMIT_FSIZE`/`RLIMIT_NOFILE`, and macOS `/usr/bin/sandbox-exec` denying network and all writes outside `tmpdir` and `/dev/null`.

5. **Conversion, Anti-Collapse Verification, and Performance Maximization**
   - Convert `Blackfrost-AI/Cyber-Frost-35B` on Apple M2 Ultra (192 GiB) into `4bit-dynamic`, `5bit-dynamic`, and `8bit-dynamic` checkpoints bundling `Cyber-Frost-35B-DFlash2` under `speculator/`.
   - Evaluate `4bit-dynamic` on Apple M5 Max (64 GiB) and `5bit-dynamic` on Apple M2 Ultra (192 GiB) against `8bit-dynamic` through the **same** `tools/bench` grader (`seceval`, `humaneval`, `math500`, `aime2024`), comparing default dynamic presets vs `--preserve-sensitive` candidates (`gates` / `trunk` / `non-expert`).
   - Accept only candidates within `<= 2.0 pp` paired accuracy of `8bit-dynamic` on `seceval` and `humaneval`, within `<= 3.0 pp` on `math500`, with zero repetition-loop collapse and `100.0%` greedy token parity (`Plain` vs `+DFlash2` and cold vs prefix-cache/SSD restore).
   - Capture `GENIE_TRACE_ATTRIBUTION=kernel:<path>` for hotspots, then measure clean wall-clock throughput with `GENIE_TRACE_ATTRIBUTION` **unset** (so `1-sync` remains active) on both M5 Max (Apple10) and M2 Ultra (Apple8). Address verified bottlenecks (including `Q5G64`/`Q8G64` PLE `PackedPleTable` + `PleGpuSlab` + `1-sync` on M2 Ultra, and `Bf16` shared-expert verify overlap if `trunk`/`non-expert` wins on quality), verify with `make verify` + `make verify negative-control`, and back-propagate findings into `.agents/skills/genie-metal-kernels-overview/`.
   - Present full M5 Max and M2 Ultra quality and performance tables to the user and upload `gpustack/Cyber-Frost-35B-MLX-{4,5,8}bit-dynamic` into `gpustack/genie` only after explicit user confirmation.

### Notes / Constraints / Caveats

- `Blackfrost-AI/Cyber-Frost-35B` has zero external LoRA tensors; all 310 Stage 2 Cyber-Heal LoRAs are merged directly into native BF16 weights (`1,466` tensors matching `Qwen/Qwen4-35B-A3B`).
- `Blackfrost-AI/Cyber-Frost-35B`'s `tiktoken.model` has SHA-256 `0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315`, byte-identical to `Qwen/Qwen4-35B-A3B`.
- `Blackfrost-AI/Cyber-Frost-35B-DFlash2` matches `RadixArk/Qwen4-35B-A3B-Dflash2` geometry identically (`5` layers, `hidden_size = 2048`, `intermediate_size = 6144`, `head_dim = 128`, `sliding_window = 2048`, `block_size = 8`, `target_layer_ids = [19, 23, 27, 31, 35]`, `mask_token_id = 248077`, `conv_kernel_size = 2`, `conv_group_size = 16`, `selector_rank = 256`, `selector_top_k = 16`, adding only `"quantization_config": null`, already accepted by [config.rs](../crates/models/dflash2/src/config.rs)).
- Keep `crates/metal` strictly model-agnostic and follow [AGENTS.md](../AGENTS.md) naming, `#![forbid(unsafe_code)]`, and dual-tier metallib rules.
- Keep `tools/convert` default `--method rtn` and `tools/bench` dataset evaluation stdlib-only (optional packages such as `huggingface_hub` imported lazily only for remote Hub operations).
- Keep local reports, credentials, hostnames, IP addresses, and timestamps out of committed prose.

### Boundaries

- **Always:**
  - Verify `100.0%` greedy parity (`Plain` vs `+DFlash2`, cold vs prefix/SSD restore) before optimizing or declaring a checkpoint valid.
  - Run `make lint`, `make test`, and (whenever Metal kernels change) `make build metallib`, `make verify`, and `make verify negative-control`.
  - Name evaluation suites in `tools/bench` after their datasets (`seceval`, `humaneval`, `math500`, `aime2024`), never after one model brand.
  - Prefer Serena MCP symbol tools during codebase navigation and cross-file edits when coordinating workers.
- **Ask first:**
  - Before uploading any converted model to Hugging Face (`gpustack/Cyber-Frost-35B-MLX-{4,5,8}bit-dynamic`) or modifying the `gpustack/genie` collection.
  - Before changing any existing tuned `crates/metal` kernel dispatch cutoff shared with shipped models.
  - Before adding any new third-party Rust or mandatory Python dependency.
- **Never:**
  - Upload models to Hugging Face before M5 Max (`4bit-dynamic`) and M2 Ultra (`5bit-dynamic`) quality and performance tests complete and the user confirms.
  - Print, log, or commit `HF_TOKEN` or host-identifying paths, usernames, or IP addresses.
  - Inherit `os.environ` (`HF_TOKEN`, real `HOME`) or allow outbound network/writes outside `tmpdir` during `humaneval` subprocess grading.
  - Overfit performance thresholds with magic constants or regress shipped `qwen3_5`, `inkling2`, `hy4_flash`, `minicpm5`, or `qwen4` behavior.

### Risks and Mitigations

- **Unsandboxed `humaneval` code execution leaking `HF_TOKEN` or crashing `genie serve`** -> Use strict allowlist `env`, `python3 -I -B -S`, `start_new_session=True` + `os.killpg(..., SIGKILL)`, POSIX `RLIMIT_*`, and macOS `/usr/bin/sandbox-exec` denying network and writes outside `tmpdir`.
- **Tokenizer divergence on 201 unmerged CJK tokens (`ignore_merges`) or `\p{M}` combining marks** -> Implement `model.ignore_merges`, `\p{M}`, and `pretokenize_regex` in [chat.rs](../crates/models/qwen4/src/chat.rs); reconstruct exact lower-rank 2-piece merges in `tools/convert`; strip `"auto_map"` and `{% generation %}`; verify bit-exact parity between `Tiktoken` and `TokenizerJson`.
- **`xhigh` truncation, `300s` timeouts, or concatenated `<think>` misgrading in `tools/bench`** -> Auto-raise `context_length` (`>= 65536`), `--eval-max-tokens` (`32768`), and `request_timeout_s` (`>= 1800s`) on `high`/`xhigh`; map `off -> "none"`; split `reasoning_content` and `<think>` blocks and grade only post-`</think>` `content`.
- **Time-bounded subset bias, unbounded drain hangs, or grader mismatch vs upstream `sympy`** -> Pin immutable 40-char commit JSON/JSONL URLs + SHA-256; deterministically shuffle with fixed seed; enforce `--eval-drain-timeout`; compute paired intersection accuracy; grade `8bit-dynamic` baseline with the same balanced-brace `\boxed{...}` + `Fraction` grader.
- **`5bit-dynamic` / `8bit-dynamic` disabling `PackedPleTable` and `1-sync` DFlash2 on M2 Ultra** -> Extend `PackedPleTable` / `PleGpuSlab` / GPU row-cache gather to `Q5G64`/`Q8G64` (or GPU `BF16` cached rows) in T6, and always measure wall `tok/s` with `GENIE_TRACE_ATTRIBUTION` unset.
- **`--preserve-sensitive` hitting `// SLOW PATH` on `Bf16` shared experts or `hyper_connection`** -> Fuse `Q5/Q6/Q8` `shared_expert_gate` at load time in T2; measure `gates` / `trunk` / `non-expert` throughput directly and add a `Bf16` shared-expert verify overlap arm in T6 if `trunk`/`non-expert` wins on quality.
- **Bundled `dflash2/` discovery or UMA byte-accounting drift across CLI, models, and planner** -> Unify resolution and non-empty `.safetensors` validation across `main.rs`, `models.rs`, and `planner.rs` (both local and remote metadata).
- **Blast radius to shipped `qwen4` / `dflash2` / Metal kernels** -> Gate any hardware-specific Metal optimization strictly by shape and GPU tier, keep existing dispatch tables intact, and run full `make verify`, `make test`, and regression checks.

## Design Details

### Commands

**Execution environments (confirmed):**
- **Local Apple M5 Max (64 GiB)**: Rust/Python build, `make lint`, `make test`, `make verify`, `4bit-dynamic` live parity, quality evaluation, attribution profiling, and performance benchmarks.
- **Remote Apple M2 Ultra (192 GiB, over SSH)**: `rsync` workspace sync, `cargo build --release`, `uv run --with huggingface_hub` model conversion (`4bit-dynamic`, `5bit-dynamic`, `8bit-dynamic`), `5bit-dynamic` & `8bit-dynamic` evaluation/profiling, and user-gated Hugging Face upload.

```sh
# Workspace lint, spec gate, and unit tests (local M5 Max)
make lint
python3 hack/lib/verify-specs.py specs/2026-12-16-cyber-frost-35b-bringup.md
make test cpu
make test convert
make test harness
cargo test -p genie
cargo test -p qwen4

# Metal kernel rebuild and verification (whenever crates/metal changes)
make build metallib
make verify
make verify negative-control

# Model conversion on Apple M2 Ultra (192 GiB; stdlib or via `uv run --with huggingface_hub` for remote HF)
PYTHONPATH=tools uv run --with huggingface_hub python3 -m convert convert \
  --source Blackfrost-AI/Cyber-Frost-35B \
  --out <out-dir>/Cyber-Frost-35B-MLX-4bit-dynamic \
  --preset q4-dynamic \
  --preserve-sensitive <gates|sensitive|trunk|non-expert> \
  --speculator Blackfrost-AI/Cyber-Frost-35B-DFlash2

PYTHONPATH=tools python3 -m convert validate --out <out-dir>/Cyber-Frost-35B-MLX-4bit-dynamic

# Generic time-bounded dataset evaluation (pre-upload local checkpoint via --model-dir)
python3 tools/bench/run.py \
  --model cyber-frost-35b \
  --model-dir genie=<out-dir>/Cyber-Frost-35B-MLX-4bit-dynamic \
  --engines genie \
  --speculative-mode both \
  --suites seceval,humaneval,math500 \
  --eval-duration 600 \
  --eval-drain-timeout 120 \
  --eval-concurrency 4 \
  --eval-reasoning-effort xhigh

# Clean wall-clock performance benchmarks (ensure GENIE_TRACE_ATTRIBUTION is unset)
python3 tools/bench/run.py \
  --model cyber-frost-35b \
  --model-dir genie=<out-dir>/Cyber-Frost-35B-MLX-4bit-dynamic \
  --engines genie \
  --speculative-mode both \
  --suites prefill,decode,cached,concurrent,multiturn

# Gated Hugging Face upload (ONLY after all tests pass and user explicitly approves)
PYTHONPATH=tools uv run --with huggingface_hub python3 -m convert upload \
  --out <out-dir>/Cyber-Frost-35B-MLX-4bit-dynamic \
  --upload-repo gpustack/Cyber-Frost-35B-MLX-4bit-dynamic \
  --upload-collection gpustack/genie
```

### Project Structure

```text
crates/genie/src/
  main.rs                 # Unified bundled speculator discovery (`dflash2/` + weight check) & CLI help
  models.rs               # Unified bundled speculator detection in `genie models`
  planner.rs              # Local + remote `dflash2/` byte accounting & precedence in `genie plan`

crates/models/qwen4/
  src/chat.rs             # `model.ignore_merges`, `\p{M}`, and `tokenizer_config.json:pretokenize_regex`
  src/model.rs            # `Q5/Q6/Q8` `shared_expert_gate` load-time fusion (+ T6 Bf16 shared-expert overlap if needed)
  src/ple.rs              # T6 `PackedPleTable` / `PleGpuSlab` / `1-sync` support for `Q5G64`/`Q8G64` PLE
  tests/parity.rs         # Tokenizer `ignore_merges`/`\p{M}` parity & `Q5/Q6/Q8` gate/PLE parity tests

tools/convert/
  cli.py                  # `--preserve-sensitive <gates|sensitive|trunk|non-expert>` & standalone `upload` subcommand
  convert/manifest.py     # Apply sensitive-tier `PrecisionRule(..., None)` after preset rules & before `--rule`
  convert/drive.py        # Always emit `README.md`, wire `--preserve-sensitive` & Qwen4 HF tokenizer synthesis
  convert/upload.py       # Standalone upload entry + `hf_[A-Za-z0-9]{16,}` regex token scrubbing
  convert/validate.py     # Negative-control check rejecting `.scales`/`.biases`/non-BF16 on `false` overrides
  convert/models/__init__.py # `ModelAdapter.build_preserve_sensitive_rules` hook
  convert/models/qwen4.py # `tiktoken.model` runtime files, ascending-rank `tokenizer.json` synthesis, Qwen4 tiers
  convert/models/{qwen3_5,inkling2,minicpm5}.py # Cross-adapter sensitive-tier declarations (refuse `non-expert` on dense)
  tests/unit/             # Offline unit tests for tokenizer synthesis, 4x4 sensitive tiers, `README.md`, `upload`, validator

tools/bench/
  run.py                  # Generic dataset suites (`seceval`, `humaneval`, `math500`, `aime2024`) + `--eval-*` CLI flags
  bench/config.py         # `cyber-frost-35b` catalog entry, explicit capability flags on `ModelSpec`, `xhigh` auto-defaults
  bench/eval_suite.py     # Immutable SHA-256 dataset fetch/cache, sandboxed `humaneval`, concurrent SSE runner, graders
  bench/runner.py         # Wire generic eval suites, separated `reasoning_content`/`content`, remove hardcoded model-key checks
  bench/report.py         # Render per-dataset accuracy, paired intersection accuracy, collapse counters, completion status
  tests/test_bench.py     # Offline mock-SSE + adversarial sandbox + grader + drain unit tests

specs/
  2026-12-16-cyber-frost-35b-bringup.md
```

### Code Style

Follow [AGENTS.md](../AGENTS.md) across Rust and Python modules. Keep Rust modules `#![forbid(unsafe_code)]`, capitalize only the first letter of acronyms (`Qwen4`, `Dflash2`, `Kv`, `Gdn`, `Qsa`, `Ple`), and name Metal kernels strictly by operator, precision, and schedule. Unified bundled-speculator discovery pattern in [main.rs](../crates/genie/src/main.rs) / [planner.rs](../crates/genie/src/planner.rs):

```rust
fn has_valid_drafter_weights(dir: &Path) -> bool {
    dir.is_dir()
        && dir.join("config.json").is_file()
        && local_safetensors_bytes(dir) > 0
}

fn discover_model_speculator(model_dir: &Path) -> Option<PathBuf> {
    let spec_candidate = model_dir.join(MODEL_SPECULATOR_SUBDIR);
    if has_valid_drafter_weights(&spec_candidate) {
        return Some(spec_candidate);
    }
    if let Some(cfg_candidate) = read_speculative_subdir_from_config(model_dir) {
        if has_valid_drafter_weights(&cfg_candidate) {
            return Some(cfg_candidate);
        }
    }
    let dflash_candidate = model_dir.join(MODEL_DFLASH2_SUBDIR);
    if has_valid_drafter_weights(&dflash_candidate) {
        return Some(dflash_candidate);
    }
    // ... existing hy4_flash dfly/ fallback
    None
}
```

### Implementation Plan

Wave 1 (`T1`, `T2`, `T3`, `T4`) has strictly disjoint `Owns:` scopes and `Blocked by: None` so all four tasks can execute concurrently in separate worktrees or parallel workers.

- [x] **T1 · Unified `dflash2/` bundled-speculator discovery & planner budgeting**
      Blocked by: None
      Owns: `crates/genie/src/{main,models,planner}.rs`
      Acceptance: `speculator/` -> safe relative `config.json:speculative_config.model` -> `dflash2/` -> `hy4_flash` `dfly/` precedence with non-empty `.safetensors` checks is unified across `main.rs` (`generate`, `serve`, `RealModelLoader`), `models.rs`, and `planner.rs` (local and remote metadata); CLI help text documents both `<model>/speculator/` and `<model>/dflash2/`; unit tests prove precedence, `../` traversal rejection, empty-dir fallthrough, `--no-speculative`, and `754 MiB` planner byte accounting.
      Verify: `cargo test -p genie && cargo clippy -p genie --all-targets -- -D warnings`

- [x] **T2 · Qwen4 tokenizer `ignore_merges`/`\p{M}` parity & `Q5/Q6/Q8` `shared_expert_gate` fusion**
      Blocked by: None
      Owns: `crates/models/qwen4/src/{chat,model}.rs`, `crates/models/qwen4/tests/**`
      Gate: review
      Acceptance: `Qwen4Tokenizer::from_tokenizer_json` parses and honors `model.ignore_merges` (whole-piece `vocab` lookup before `bpe_merge_strings`), `DEFAULT_QWEN_SPLIT_PATTERN` includes `\p{M}`, and `Qwen4Tokenizer::open_dir` honors `tokenizer_config.json:pretokenize_regex` for `tiktoken.model`; `try_build_router_and_shared_gate_bf16` fuses `Q5/Q6/Q8` `[1, H]` `shared_expert_gate` at load time; unit and GPU parity tests prove bit-exact token parity on unmerged CJK phrases and combining marks plus FP64 CPU-vs-GPU parity for fused `Q5/Q6/Q8` `shared_expert_gate`.
      Verify: `cargo test -p qwen4 && cargo clippy -p qwen4 --all-targets -- -D warnings`

- [x] **T3 · `tools/convert` `--preserve-sensitive`, `tiktoken.model` -> `tokenizer.json` synthesis, `README.md`, & `upload` CLI**
      Blocked by: None
      Owns: `tools/convert/**`
      Gate: review
      Acceptance: `--preserve-sensitive <gates|sensitive|trunk|non-expert>` works across all four `ModelAdapter`s (applied after preset rules and before `--rule`, cleanly refusing `non-expert` on dense `qwen3_5`); `qwen4` preserves `tiktoken.model` + Qwen4 scripts, synthesizes stdlib-only HF `tokenizer.json` (ascending-rank 2-piece merges + `"ignore_merges": true` + `ByteLevel` pre-tokenizer/post-processor/decoder), strips `"auto_map"` in `<out>/tokenizer_config.json`, and emits pure-Jinja2 `chat_template.jinja` without `{% generation %}`; `convert_model` always emits `<out>/README.md`; `convert upload` supports post-validation standalone upload; `redact_token` scrubs `hf_[A-Za-z0-9]{16,}` patterns; `validate_output` rejects `false` overrides carrying `.scales`/`.biases` or non-`BF16` dtypes; all offline unit tests pass.
      Verify: `make test convert`

- [x] **T4 · `tools/bench` generic time-bounded dataset eval suites (`seceval`, `humaneval`, `math500`, `aime2024`) & `cyber-frost-35b` catalog**
      Blocked by: None
      Owns: `tools/bench/**`
      Gate: review
      Acceptance: `cyber-frost-35b` is registered in `MODEL_CATALOG` (`bundled_speculator_subdir="speculator"`) and GDN/MoE/kapitsa capability flags live on `ModelSpec`; generic dataset suites `seceval`, `humaneval`, `math500`, and `aime2024` support `--eval-duration`, `--eval-drain-timeout`, `--eval-max-items`, `--eval-concurrency`, `--eval-reasoning-effort` (`off -> "none"`), auto-raised `xhigh` context/max-tokens/timeout defaults, separated `reasoning_content`/`content` grading, immutable 40-char commit JSON/JSONL SHA-256 caching (stdlib-only), fixed-seed shuffling + paired intersection reporting, balanced-brace `\boxed{...}` + `Fraction` grading, collapse counters, and OS/env/process-group sandboxed `humaneval` execution (`sandbox-exec`, allowlist `env`, `python3 -I -B -S`, `killpg`, `RLIMIT_*`); all offline unit tests pass.
      Verify: `make test harness`

- [x] **T5 · M2 Ultra conversion (`4bit/5bit/8bit-dynamic` + `--preserve-sensitive` candidates) & cross-chip greedy parity gate**
      Blocked by: T1, T2, T3
      Owns: `specs/2026-12-16-cyber-frost-35b-bringup.md`
      Gate: review
      Acceptance: `Blackfrost-AI/Cyber-Frost-35B` + bundled `Blackfrost-AI/Cyber-Frost-35B-DFlash2` (`speculator/`) are converted on Apple M2 Ultra (192 GiB) into `8bit-dynamic`, `5bit-dynamic`, and `4bit-dynamic` (plus `--preserve-sensitive` candidates as needed), passing `tools/convert validate` with zero findings; live tokenizer check proves bit-exact token parity (`Tiktoken` vs emitted `tokenizer.json`, including 201 CJK phrases); live M5 Max (`4bit-dynamic`) and M2 Ultra (`5bit-dynamic`) smoke runs prove `100.0%` greedy parity (`Plain` vs `+DFlash2`, cold vs Radix prefix-cache + SSD Cold Tier restore).
      Verify: `PYTHONPATH=tools python3 -m convert validate --out <dir> && make lint && make test cpu`

- [x] **T6 · Dual-chip anti-collapse evaluation, attribution profiling & zero-regression optimization**
      Blocked by: T4, T5
      Owns: `crates/models/qwen4/src/**`, `crates/engine/src/qwen4_resident.rs`, `crates/metal/**`, `tools/verify/**`, `.agents/skills/genie-metal-kernels-overview/**`
      Gate: review
      Acceptance: `tools/bench` `seceval`, `humaneval`, `math500` (and `aime2024`) confirm `4bit-dynamic` (M5 Max) and `5bit-dynamic` (M2 Ultra) meet `<= 2.0 pp` paired delta on `seceval`/`humaneval` and `<= 3.0 pp` on `math500` vs `8bit-dynamic` (same grader), with zero repetition-loop collapse; `GENIE_TRACE_ATTRIBUTION=kernel:<path>` identifies hotspots and clean wall-clock runs (attribution unset) measure optimal Plain vs `+DFlash2` performance across `prefill`, `decode`, `cached`, `concurrent`, `multiturn`, and `agentx`; verified optimizations (such as `Q5G64`/`Q8G64` PLE `PackedPleTable` + `1-sync` on M2 Ultra and `Bf16` shared-expert verify overlap if needed) pass all workspace/GPU verification gates with zero regression on shipped models and update `.agents/skills/genie-metal-kernels-overview/`.
      Verify: `make lint && make test && make verify && make verify negative-control`

- [ ] **T7 · User-gated Hugging Face upload & `gpustack/genie` collection registration**
      Blocked by: T6
      Owns: `specs/2026-12-16-cyber-frost-35b-bringup.md`
      Gate: review
      Acceptance: Full M5 Max (`4bit-dynamic`) and M2 Ultra (`5bit-dynamic`) accuracy, collapse, and throughput tables are presented to the user; only after explicit user confirmation, `gpustack/Cyber-Frost-35B-MLX-{4,5,8}bit-dynamic` are uploaded via `convert upload` and registered in `gpustack/genie` with `HF_TOKEN` never echoed, and public repo accessibility + collection membership are verified.
      Verify: `curl -sfI https://huggingface.co/gpustack/Cyber-Frost-35B-MLX-4bit-dynamic && curl -sf https://huggingface.co/api/collections/gpustack/genie | grep -q Cyber-Frost-35B-MLX-8bit-dynamic`

### Test Plan

[x] I/we understand the owners of the involved components may require updates to existing tests to make this code solid enough prior to committing the changes necessary to implement this enhancement.

#### Prerequisite testing updates

- Extend synthetic Qwen4 fixture builder in `tools/convert/tests/unit/test_qwen4.py` to support `tiktoken.model`-only checkpoints with `"auto_map"` in `tokenizer_config.json` and multi-piece unmerged CJK entries.
- Add a deterministic local mock OpenAI SSE server fixture in `tools/bench/tests/test_bench.py` capable of emitting separated `reasoning_content`/`content`, inline `<think>...</think>`, unclosed `<think>` truncations, and deliberate timeout hangs for offline `eval_suite.py` verification.

#### Unit tests

- `crates/genie` (`cargo test -p genie`): `dflash2/` auto-discovery precedence (`speculator/` > `speculative_config.model` > `dflash2/` > `dfly/`), `../` path-traversal rejection, weightless `speculator/` fallthrough to valid `dflash2/`, `--no-speculative` opt-out, and `754 MiB` `bundled_speculator_bytes` accounting across `generate`, `serve` (`RealModelLoader`), local/remote `plan`, and `models`.
- `crates/models/qwen4` (`cargo test -p qwen4`): `TokenizerJson` `model.ignore_merges` whole-piece lookup parity vs `Tiktoken` on synthetic 3+-piece unmerged CJK tokens, `\p{M}` combining marks (`e\u{0301}`), `pretokenize_regex` loading, and `Q5/Q6/Q8` `shared_expert_gate` load-time fusion parity vs FP64 CPU reference.
- `tools/convert` (`make test convert`): `--preserve-sensitive` across `{gates,sensitive,trunk,non-expert}` x `{qwen4,qwen3_5,inkling2,minicpm5}` (including dense `qwen3_5` `non-expert` refusal), precedence (`preset` < `--preserve-sensitive` < `--rule`), Qwen4 `block_inject_weight` `false` alias mirroring, `tiktoken.model` -> `tokenizer.json` synthesis with `"auto_map"` stripping and `{% generation %}` omission, non-upload `README.md` emission, standalone `convert upload` CLI dry/mock validation, `hf_*` regex token redaction, and `validate_output` negative control rejecting `.scales`/`.biases` or non-`BF16` dtype on `false` overrides.
- `tools/bench` (`make test harness`): `cyber-frost-35b` catalog & `ModelSpec` capability flags, adversarial `humaneval` sandbox tests (blocking `HF_TOKEN` env access, outside-`tmpdir` file writes, outbound network, and orphan grandchildren on timeout), separated `<think>` grading & `truncated_thinking` counting, `--eval-duration` + `--eval-drain-timeout` cancellation, fixed-seed shuffling + paired intersection accuracy calculation, nested `\boxed{\frac{14}{3}}` + `Fraction` math grading, and repetition/CJK collapse counting.

#### Integration tests

- `crates/models/qwen4/tests/parity.rs` and `crates/engine` (`cargo test -p qwen4 && cargo test -p engine qwen4`): deterministic synthetic `qwen4_moe` + `<model>/dflash2/` GPU parity across `Plain` vs `+DFlash2` (`c = 1` and `c = 4`), `Bf16` `shared_expert_gate`/`shared_expert.*_proj`, `Q5G64` experts and PLE (`PackedPleTable` / `1-sync`), and cold prefill vs hot Radix prefix-cache and SSD Cold Tier restart (`100.0%` greedy token parity).
- `tools/verify` (`make verify && make verify negative-control`): required whenever T6 touches any Metal kernel in `crates/metal`, confirming both accuracy vs FP64/FP32 reference and perturbation rejection on negative controls with zero regression on existing shipped kernel suites.

#### e2e tests

- **Apple M5 Max (64 GiB) — `4bit-dynamic` + `Cyber-Frost-35B-DFlash2`**: Live `genie serve` end-to-end runs covering (a) `100.0%` greedy parity (`Plain` vs `+DFlash2`, cold vs Radix + SSD Cold Tier restore), (b) `tools/bench` `seceval`, `humaneval`, `math500` (and `aime2024`) quality and anti-collapse verification against `8bit-dynamic`, and (c) `prefill`, `decode`, `cached`, `concurrent`, `multiturn`, and `agentx` throughput and Peak RSS guardrails (`GENIE_TRACE_ATTRIBUTION` unset).
- **Apple M2 Ultra (192 GiB) — `5bit-dynamic` & `8bit-dynamic` + `Cyber-Frost-35B-DFlash2`**: Live conversion validation (`tools/convert validate` == 0 findings), live tokenizer parity (`Tiktoken` vs emitted `tokenizer.json`), `8bit-dynamic` reference grading through the exact same `tools/bench` grader, `5bit-dynamic` `seceval`/`humaneval`/`math500` anti-collapse verification, `1-sync` speculative verification, and clean wall-clock performance benchmarks.

## Alternatives

1. **Mutate default `q4-dynamic` in `tools/convert/convert/models/qwen4.py` globally**
   - *Rejected*: Changing default `*bit-dynamic` breaks parity with published `gpustack/Qwen4-35B-A3B-MLX-*bit-dynamic` checkpoints and forces a fixed VRAM/bandwidth bill on models that do not need extra BF16 layers. An opt-in `--preserve-sensitive` flag works across every model adapter with zero blast radius.
2. **Copy only `tiktoken.model` without emitting `tokenizer.json` / `chat_template.jinja`**
   - *Rejected*: Genie reads `tiktoken.model` natively, but published `gpustack/genie` MLX repositories are tagged for `mlx-lm` / `mlx-vlm` compatibility and fail in downstream MLX runtimes without `tokenizer.json`.
3. **Name the new evaluation harness after one model (`cyber-frost` suite) in `tools/bench`**
   - *Rejected*: Naming suites by their datasets (`seceval`, `humaneval`, `math500`, `aime2024`) keeps `tools/bench` reusable across all models and engines.
4. **Compare stdlib `MATH-500` grading directly against upstream `sympy`-graded BF16 numbers**
   - *Rejected*: Differences between stdlib LaTeX normalization and `sympy` can create a `3–6 pp` grading artifact larger than the `<= 3.0 pp` collapse gate. Evaluating the local `8bit-dynamic` baseline through the exact same `tools/bench` grader guarantees apples-to-apples collapse detection.

## Open Questions

1. Which `--preserve-sensitive` tier (none, `gates`, `trunk`, or `non-expert`) delivers the best measured accuracy-versus-speed Pareto point for published `gpustack/Cyber-Frost-35B-MLX-4bit-dynamic` (M5 Max) and `5bit-dynamic` (M2 Ultra)? Settled empirically in T6 before upload approval.
2. For `5bit-dynamic` on M2 Ultra (192 GiB), does extending `PackedPleTable` + `PleGpuSlab` + `1-sync` to `Q5G64`/`Q8G64` match `Q4G64` PLE `1-sync` decode throughput, or should `q5-dynamic` keep disk-backed PLE at `Q4G64` if quality is identical? Settled empirically in T5–T6.
3. Exact 40-char immutable Hugging Face commit URLs and SHA-256 checksums for the stdlib JSON/JSONL mirrors of `seceval`, `humaneval`, `math500`, and `aime2024` will be pinned and verified during T4.
