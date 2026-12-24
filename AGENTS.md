# Genie

Genie is a macOS inference engine for Apple Silicon. It ships as one Rust binary.

## Project Structure

- `crates/genie/` — binary entry point and command-line interface.
- `crates/engine/` — inference scheduling and execution.
- `crates/metal/` — GPU resources, kernels, and pipeline management.
- `crates/models/` — model configuration, weight loading, and model implementations.
- `crates/cache/` — inference state and prefix caching.
- `crates/sampling/` — logit transforms and token sampling.
- `crates/spec/` — speculative decoding.
- `crates/vision/` — visual input processing.
- `crates/server/` — API protocols and request handling.
- `tools/` — development tools: `bench/` for multi-engine performance benchmarks, `convert/` for model conversion, `report/` for external evaluation and leaderboard reporting, and `verify/` for shipped Metal kernel correctness and negative-control verification (`make verify`).
- `hack/` — scripts behind the Makefile and developer checks.
- `docs/` — usage guides for serving, conversion, and benchmarking.
- `specs/` — specifications named `yyyy-MM-dd-slug.md` by initial creation date.

## Architecture

Keep scheduling in `crates/engine`, model-agnostic device access and kernels in `crates/metal`, and architecture-specific logic in `crates/models/<model>/`.
The main inference path runs on Metal GPU (with startup-calibrated ANE prefill where eligible). Workspace libraries are internal; do not add Python bindings or external library targets.

Read the owning repository skill before changing a subsystem, and check `specs/` and source code before claiming behavior:

- **Architecture & crate map**: [`.agents/skills/genie-overview/SKILL.md`](.agents/skills/genie-overview/SKILL.md)
- **Metal kernels, hardware routing & Roofline KB**: [`.agents/skills/genie-metal-kernels-overview/SKILL.md`](.agents/skills/genie-metal-kernels-overview/SKILL.md)
- **New model bring-up (KV, prefix cache + SSD cold tier, speculators, parity)**: [`.agents/skills/genie-model-bringup/SKILL.md`](.agents/skills/genie-model-bringup/SKILL.md)
- **Code review / Issues & PRs / Release / Reporting**: [`.agents/skills/genie-code-review/SKILL.md`](.agents/skills/genie-code-review/SKILL.md), [`.agents/skills/genie-issue-pr/SKILL.md`](.agents/skills/genie-issue-pr/SKILL.md), [`.agents/skills/genie-release/SKILL.md`](.agents/skills/genie-release/SKILL.md), [`.agents/skills/genie-report/SKILL.md`](.agents/skills/genie-report/SKILL.md) *(explicit-only)*

## Finding sources

- Confirm the checkout, branch, and uncommitted changes before making claims.
- Search local code with `rg` first. Read callers and tests before changing a contract.
- Verify upstream behavior against official documentation or source for the dependency in use.
- Cite evidence for consequential claims. Separate observed behavior, design intent, and inference.
- If code, guides, and specs disagree, report the difference and check the owning spec.

## Development

Use `make help` for available commands. Common developer gates are:

```sh
make lint
make test
make build
make package
make ci
```

To verify commit messages and DCO trailers against a local baseline, run
`make lint commits <local-ref>` (with `COMMITSAR_BIN` pointing to `commitsar`
when enforcing commit-style rules). Read tool requirements and workspace
settings from scripts and Cargo manifests.

For focused checks, use:

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

- State assumptions and acceptance criteria before editing. Surface unclear choices.
- Keep changes scoped. Prefer simple code and avoid speculative abstractions or dependencies.
- Follow Conventional Commits. Write English commit messages, limit body lines to 72 characters, and use `git commit -s`.
- Read [CONTRIBUTING.md](CONTRIBUTING.md) for the full commit, review, and gate procedure.
- Keep repository documents self-contained. Link to committed files with relative paths.
- Keep local reports, credentials, timestamps, and host identifiers out of committed prose.
- Write short sentences and plain comments. Explain constraints and reasons; omit conversation history.

## Rust conventions

Follow the [Rust Style Guide](https://doc.rust-lang.org/style-guide/) and
[API naming guidelines](https://rust-lang.github.io/api-guidelines/naming.html).
Use American English spelling (`normalize`, `serialize`, `color`, `canceled`)
in all Rust identifiers.

- Let `cargo fmt` handle formatting. Respect workspace lints.
- Return `Result` for expected failures. Avoid panics on untrusted input.
- Prefer borrowing. Clone when a separate owned value is needed.
- Keep interfaces small. Document behavior and constraints at module boundaries.
- Keep concurrency and shared mutable state limited and justified.
- Change dependencies, workspace settings, or lint policy only within the owning spec.

### Naming standard (all workspace crates)

- **Types, traits, structs, and enum variants (`UpperCamelCase`):**
  - Capitalize only the first letter of multi-letter acronyms (`Bf16`, `Fp16`,
    `Fp8`, `F32`, `I8`, `Kv`, `Gdn`, `Moe`, `Swa`, `Gpu`, `Cpu`, `Ane`, `Mil`,
    `Fwht`, `Qkv`, `Mlp`, `Ffn`, `Dtype`, `Vlm`, `Sse`, `Http`, `Api`, `Json`,
    `Ttl`, `Lpm`, `Rss`, `Crc32c`, `Mrope`, `Xml`, `Lm`). Avoid `UPPER2+`
    acronyms (such as `DType`, `MoE`, `GPU`, `KV`) and trailing underscores
    (`Pattern_`, `Model_`).
  - Name fallible error types `<Subject>Error` (not bare `Error`, `*Refusal`,
    `*Failure`, or `*Miss`). Reserve `*Outcome` / `*Report` for non-error
    summaries.
  - Never reuse one type name with inverted semantics across crates (use
    `*Overrides` for `Option`-wrapped layers and `*Params` / `*Defaults` for
    resolved values).
  - Keep `crates/metal` model-agnostic: name types, modules, and dispatch
    tables by operator mechanism (e.g., `RelPosAttention`, `LoopController`,
    `SituActivation`, `HardwareTier::{BaselineMma, HalfMma, TensorOps}`), never
    by model brand (`Inkling2*`) or chip family unless hardware-exclusive.

- **Functions and methods (`snake_case`):**
  - Constructors: `new`, `open` (files/devices/models), `from_*`, `with_*`
    (consuming builder updates). Put optional knobs on a config/builder instead
    of proliferating `open_with_*_and_*` permutations.
  - Getters & setters: name getters without `get_` (`ttl_ms(&self)`,
    `value_or(&self, ...)`). Use `set_<field>(&mut self, ...)` for mutating
    setters.
  - Predicates: use `is_*`, `has_*`, `can_*`, or `supports_*` for pure
    `&self -> bool` queries. Standardize GPU capability checks on
    `supports_<feature>(&self) -> bool` (avoid `offers_*`), mirrored
    symmetrically between `Device` and `Encoder`.
  - Conversions: `as_*` for cheap borrowed or `Copy` views, `into_*` for
    consuming conversions, `to_*` for allocating/costly conversions (any
    `-> Vec<u8>` serializer must be `to_bytes`, never `as_bytes`).
  - GPU/dispatch helpers: `encode_<op>[_<precision>][_<schedule>]` for encoder
    wrappers, `resolve_<domain>_entry` for dispatch lookups, and
    `required_<domain>_kernels` for kernel-list collectors.

- **Fields and variables (`snake_case`):**
  - Canonical model/linear dimensions: `hidden_size`, `intermediate_size`,
    `out_features`, `in_features`, `head_dim`, `rotary_dim`, `rel_dim`,
    `seq_len`, `rows` (avoid `d_model`, `d_ffn`, `d_rel`, `out_f`/`in_f`).
  - Counts: use `*_count` for internal counts (`layer_count`, `entry_count`)
    and `num_*` for model/attention geometry (`num_heads`, `num_q_heads`,
    `num_kv_heads`, `num_experts`, `num_layers`); avoid `n_*` prefixes and bare
    plurals.
  - Bounds: always put `min_*` and `max_*` as prefixes (`min_proposals`,
    `max_body_bytes`, `max_stop_strings`), never `minimum_*` / `maximum_*` or
    `*_max`.
  - Units & durations: always suffix raw numeric sizes and durations
    (`*_bytes`, `*_tokens`, `*_pixels`, `*_ms`, `*_us`, `*_secs`); omit unit
    suffixes on `std::time::Duration` fields (`poll_interval: Duration`) and
    use `*_at` for `Instant` timestamps (`last_used_at`).

- **Constants and statics (`SCREAMING_SNAKE_CASE`):**
  - Prefix defaults with `DEFAULT_*` and bounds with `MIN_*` / `MAX_*` (never
    `MINIMUM_*` / `MAXIMUM_*`). Use `TOLERANCE_ABS` / `TOLERANCE_REL`.
  - Suffix environment-variable names with `*_ENV`, HTTP headers with
    `*_HEADER`, raw numeric units with `*_BYTES` / `*_PIXELS` / `*_MS` /
    `*_SECS` / `*_TOKENS`, and `Duration` constants with `*_INTERVAL` /
    `*_TIMEOUT` / `*_DELAY` / `*_WINDOW`.
  - Kernel manifests: `<OP>_KERNEL: &str` for every dispatched kernel (no raw
    kernel string literals at dispatch sites), `<GROUP>_KERNELS: &[&str]` for
    lists, `<GROUP>_KERNEL_STEM: &str` for library stems, and
    `<DOMAIN>_DISPATCH_TABLE` for dispatch matrices.

- **Wire-frozen external boundaries:**
  - OpenAI, Anthropic, Hugging Face `config.json` / `generation_config.json`,
    and CLI flags are wire-frozen. Preserve external names with
    `#[serde(rename = "...")]` when an internal Rust field name differs.

## Metal kernel conventions

- **First-principles performance rule (Rule #1 for every improvement, enhancement, or speedup — NO magic-constant tuning):**
  - Never fall into the magic-constant tuning trap: do NOT repeatedly tweak arbitrary ratios, floors, probability cutoffs, or buffer-size numbers until one benchmark slice improves, overfitting to a narrow boundary and sacrificing generality and flexibility.
  - Solve performance problems at their physical root causes: **UMA memory bandwidth**, **compute/matrix utilization and GPU core occupancy**, **kernel fusion (fewer DRAM round-trips and dispatches)**, **CPU/GPU/NVMe overlap (sync elimination)**, and **hardware-sensed or geometry-derived sizing** (Roofline `M_ridge`, measured cost-vs-yield curves, actual byte geometry).
  - Every threshold or dispatch cutoff MUST map to a real physical or architectural boundary (e.g. hardware tile width, TG SRAM occupancy limit, storage mode, or exact byte capacity), never an empirical magic ratio fitted to one trace.
- Read [`.agents/skills/genie-metal-kernels-overview/SKILL.md`](.agents/skills/genie-metal-kernels-overview/SKILL.md) before writing, tuning, or routing Metal kernels.
- Enforce **two-tier kernel ownership and blast-radius isolation** (see `references/common/kernel_generality_and_blast_radius.md`):
  - Keep `crates/metal` strictly for **generic, shape-parameterized operator primitives**. Never mutate an existing tuned kernel or dispatch cutoff in place for one model's unusual shape if it could regress other models; add a shape-/tier-gated dispatch variant and verify both new and existing canonical shapes under `make verify` and microbenchmarks.
  - Keep **model-specific or architecture-peculiar kernels and fused glue** (custom vision patching/CLS/LayerScale, hardcoded channel splits, model-specific loop controllers or checkpoint adapters) owned and isolated inside `crates/models/<model>/` to contain blast radius; promote to `crates/metal` only once reused across architectures with a fully shape-generic contract.
- Whenever a change produces new hardware-verified Metal knowledge (a new kernel or tile sweep, Roofline measurement, SDK/compiler gotcha, or refuted optimization), trace back and update `.agents/skills/genie-metal-kernels-overview/` in the same change.
- Name Metal kernel files, kernel functions, `.family` sidecars, route helpers, and Rust projection variants strictly by **operator mechanism, precision, and schedule** — never by model brand (avoid `nn_inkling2*` / `inkling2_*` in `crates/metal`) and never by the chip where they were first prototyped.
- Follow the kernel identifier grammar `<op>[_<subop>]_[<w_dtype>_][<a_dtype>_][<schedule>][_m<tile>|_r<rows>]` using canonical precision tokens (`f32`, `f16`, `bf16`, `i8`, `fp8`, `q4`, `q5`, `q6`, `q8`):
  - **NEVER** use `_m1`–`_m15` (especially `_m1`, `_m2`, `_m3`, `_m4`, `_m5`, `_m8`) in Metal kernel names, Rust kernel constants/encoder helpers, or `tools/verify` suite names to mean row/token counts — they are easily misread as Apple Silicon chip generations (`M1`–`M5`).
  - **ALWAYS** use `_r<rows>` (`_r1`, `_r2`, `_r3`, `_r8`, etc.) for single-token and small-batch row/token counts (e.g., `*_r1_f32`, `*_r2`, `*_r8`), and reserve `_m<tile>` strictly for matrix tile sizes `>= 16` (`_m16`, `_m32`, `_m64`, `_m128`).
- Use a GPU-family suffix or prefix (`apple8`, `apple9`, `apple10`, etc.) only when a kernel or code path is strictly exclusive to that hardware family and cannot serve other families.
- Express hardware eligibility in `.family` sidecars and `crates/metal/kernels/machines.table` rather than baking chip names into generic kernel names.
- **Compiler-derived parameter layouts and buffer sizing (no hand-counted byte literals):**
  - Mirror every Metal constant-buffer `struct` with a 1:1 `#[repr(C)]` Rust struct and derive its byte length with `std::mem::size_of::<T>()` (never hand-count `[0u8; N]` sizes or manual byte offsets across fields).
  - Express element widths, vector alignments, and stride checks with type-derived expressions (`size_of::<[u16; 8]>()`, `size_of::<[f32; 2]>()`, `align_of::<T>()`) rather than raw `4`/`8`/`16` literals, and verify new constant-buffer bindings under `MTL_DEBUG_LAYER=1` so Metal API validation checks `bytes.length` against the shader's `sizeof(struct)`.

## Testing conventions

- Test observable behavior and contracts, with deterministic inputs and fixtures.
- Cover failure paths. Fail immediately when setup invalidates a test.
- For a bug fix, reproduce the failure before changing code.
- For numerical work, name the reference and tolerance in the test.
- Feed new validation gates an input they must reject before trusting them.
- Keep CPU, mock, GPU, and performance evidence distinct. A passing build does not prove inference correctness.
- Run checks that cover the change. Documentation-only edits need content and link checks, not new Rust tests.
