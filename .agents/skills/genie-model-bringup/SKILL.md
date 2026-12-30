---
name: genie-model-bringup
description: >-
  End-to-end runbook for onboarding a new LLM, VLM, MoE, hybrid-recurrence, or
  speculative-drafter architecture into Genie on Apple Silicon (Rust + Metal).
  Use whenever inspecting a new Hugging Face checkpoint, scoping a new model
  bring-up spec, reusing crates/models/blocks and crates/metal primitives,
  wiring config/weights/KV/prefix-cache/continuous-batching/speculators/vision,
  or building CPU/GPU parity, converter, and benchmark gates for a new model.
---

# Genie New-Model Bring-Up Playbook (`genie-model-bringup`)

> **Core Principle**: Correctness before speed, reuse before duplication, and blast-radius isolation by default. Never optimize or fuse kernels for a new model until its single-token (`M = 1`) greedy output matches an exact reference (`100.0%` parity), and never mutate tuned `crates/metal` kernels in place in a way that could regress existing models.

```text
.agents/skills/genie-model-bringup/
├── SKILL.md                                  # 8-phase bring-up workflow & non-negotiable gates
├── scripts/
│   └── inspect_hf_model.py                   # Zero-download HF/local checkpoint & speculator inspector
└── references/
    ├── architecture_touchpoints.md           # Exact Genie crate touchpoints (blocks/metal/engine/server/cli/tools)
    ├── parity_and_verification.md            # Layer-by-layer oracle parity, negative controls, & benchmark gates
    └── speculative_and_streaming.md          # Drafter wiring (DFlash2/MTP/DFly2) & oversized MoE/NVMe streaming
```

---

## 8-Phase Bring-Up Workflow

Execute these phases strictly in order. Do not skip Phase 0 or Phase 3.

### Phase 0 — Zero-Download Checkpoint & Speculator Recon
Before writing a spec or downloading tens/hundreds of GiB of weights, inspect the checkpoint's exact `config.json`, quantization overrides, safetensors headers (via HTTP Range requests), speculator subdirectory (`speculator/`, `dfly/`), external table manifests (`engram-store.json`), and chat template:

```sh
python3 .agents/skills/genie-model-bringup/scripts/inspect_hf_model.py <hf-owner/repo | /local/model/dir>
```

Record:
1. `model_type`, `architectures`, layer count, hybrid layer schedule (`layer_types`, `swa_pattern`, `mlp_layer_types`), attention geometry (`MLA`/`GQA`/`SWA`/`DSA`/RelPos/sinks/RoPE/MRoPE), and residual structure (standard, `AttnRes`, `IHC` hyper-connections).
2. Exact safetensors tensor naming, **per-shard `data_base % 16` alignment** (safetensors headers only guarantee byte/8B alignment; real MLX checkpoints routinely have `data_base % 16 ∈ {2, 4, 7, 8, 9}`), outer shapes, fused vs split projections (`w13`/`gate_up_proj` vs `gate_proj`+`up_proj`), and per-tensor quantization map (`bits ∈ {4,5,6,8}`, `group_size = 64`, `BF16`/`F32`). Note: signed (negative) affine `scales` are valid in MLX checkpoints; inspect Layer 1 `switch_mlp.gate_up_proj` empirically to verify **split-halves `[0..I, I..2I]`** vs **row-interleaved `[g0, u0, ...]`**.
3. **Norm weight centering (`w` vs `1 + w`)**: never trust `config.json` alone — `config.json` does not record whether an exporter ran `mlx_lm.convert`'s `sanitize()` pass (which pre-folds `+1.0` into zero-centered RMSNorm weights across publishers, as seen on both Qwen3.5/3.8 and Qwen4, whereas raw HF and `mlx-vlm` flat exports keep zero-centered `w`). Inspect the Range-sampled `*norm*.weight` `mean / min / max` from `inspect_hf_model.py` to confirm whether each norm family is centered near `0.0` or `1.0`.
4. Memory footprint breakdown (keeping external NVMe tables separate from `probe_auto_context_input` GPU weight budgets): non-expert trunk bytes, routed MoE expert bytes, external NVMe lookup tables (`engram-store.json`), and bundled speculator bytes (`DFlash2` / `MTP` / `DFly2`, noting mixed target/drafter bit-widths so `Q4` drafter kernels are never omitted when the target trunk is `Q8G64`/`BF16`).
5. Speculator & vision subtleties: check optional tensors (`confidence_head` may be absent), `mtp_fusion.gate` value distribution (raw elementwise gate vs sigmoid), whether `h_{a-1}` taps post-`model.norm` vs pre-norm, and vision `position_embedding` CLS slot (`Row 0` unused on `128^2 + 1`), NHWC vs NCHW Conv2d layout, `GELU(tanh)` vs `GELU(erf)`, `align_corners=False` bilinear `scale_factor`, and Engram vision-token masking.
6. **Tokenizer, chat template & post-training recipe check (idiot-proofing)**:
   - Check whether the checkpoint ships `tokenizer.json` or only `tiktoken.model` + Python `tokenization_*.py` (`auto_map` requiring `trust_remote_code=True`), whether `tokenizer_config.json` specifies `pretokenize_regex` (e.g. `\p{M}` combining marks), and whether a standalone `chat_template.jinja` or `tokenizer_config.json["chat_template"]` exists.
   - For fine-tuned / post-trained derivatives, check the model card / recipe for **merged LoRA layers** (e.g. trunk/attention/shared-expert vs routed MoE experts) to identify quantization-sensitive layers early for `--preserve-sensitive` A/B testing.

### Phase 1 — Reuse Audit, Two-Tier Ownership & `/my-spec -> /my-plan -> /my-crew`
Read [`references/architecture_touchpoints.md`](./references/architecture_touchpoints.md) and `.agents/skills/genie-metal-kernels-overview/references/common/kernel_generality_and_blast_radius.md`:
- **Reuse first**: check `crates/models/blocks` (`moe`, `swa`, `shortconv`, `looped`, `attn_res`), `crates/metal` (`linear_dispatch`, `nn_moe_grouped`, `nn_mla`, `nn_dsa_indexer`, `nn_ihc_engram`, `nn_attn_paged`, `nn_gdn`, `nn_mrope`, `nn_vision`, `nn_state_codec`), `crates/cache` (`KvPagePool`, `RadixCache`), and `crates/spec` (`TreeSpec`, `VerifyBudget`, `BlockLoop`).
- **Two-tier ownership & dual-tier metallib contract (`hack/lib/build-metallib.sh`)**:
  - `crates/metal` & `crates/models/blocks`: strictly model-agnostic, shape-parameterized primitives (no model brand names; additive shape-gated variants only).
  - Metal 4 `mpp::tensor_ops` shaders MUST keep pure Metal 3 shaders in `<stem>.metal` (`genie.metallib`, Apple7–Apple11) and isolate Metal 4 shaders in `<stem>_tensor.metal` paired with `<stem>_tensor.tensor` (`genie-tensor.metallib`, Apple10+ `-std=metal4.0`). Register functions in `crates/metal/src/metallib.rs` (`TENSOR_KERNEL_FUNCTIONS`, etc.) and `wrapper_fallbacks` in `crates/metal/src/nn.rs`.
  - `crates/models/<arch>/`: model-specific config parsing, weight loading, custom glue kernels, loop/layer orchestration, and chat/vision framing.
- **Spec, Plan & Wave Orchestration (`/my-spec -> /my-plan -> /my-crew`)**:
  - Write a self-contained KEP spec in `specs/yyyy-MM-dd-<slug>.md` (`/my-spec`), validate it with `python3 hack/lib/verify-specs.py`, and decompose into a dependency-aware task DAG (`/my-plan`) with **exclusive file-ownership scopes** before dispatching parallel waves (`/my-crew`).
  - When parallel Metal workers add or edit `.metal` shaders, have the coordinator run `make build metallib` centrally once after wave merge rather than running concurrent metallib rebuilds inside worker worktrees.

### Phase 2 — Config, Tokenizer, Chat Framing & Zero-Copy Weight Loader
1. Parse `config.json` and `generation_config.json` with strict validation; preserve wire-frozen external keys using `#[serde(rename = "...")]`.
2. **Universal safetensors / GGUF v3 zero-copy vs aligned memory-load rule**:
   - **GGUF v3 sharded checkpoints (`blocks::gguf` + `blocks::gguf_tokenizer`)**: parse GGUF v3 headers/KV metadata across all 5 supported architectures (`deepseek41`, `qwen4exp`, `hy_v4_flash`, `nemochonk`, `muse-glimmer`) without `config.json` or `tokenizer.json`, map each backbone shard once via page-aligned (`16 KiB`) `MAP_PRIVATE` (`map_copy`) zero-copy `mmap` verified `<= MTLDevice.maxBufferLength`, keep `unsafe` strictly inside `mmap.rs`, compute 64-bit `ulong` offsets inside MSL (`device const uchar*` + `packed_ushort2` for `% 4 == 2` row strides like `K = 2304` and `Q1_0`), auto-discover split shards (`-00001-of-`) and sibling/parent PLE-only shards (`per_layer_token_embd.weight` in `BF16`, `Q8_0`, or `IQ4_NL` sized by `row_bytes` in host Clock-LRU), wire explicit shards via `EngineConfig.extra_gguf_shards` (`--gguf-shard` / `--ple` / `GENIE_GGUF_SHARDS` / `GENIE_PLE`), exclude external NVMe PLE/Engram bytes from GPU UMA weight budgets (`backbone_weight_bytes`), and key SSD Cold Tier namespaces on `(backbone quant identity, PLE format/source, mmproj identity)`.
   - **GGUF `mmproj`, `dfly` Hub filtering, `tekken-num3`, & zero-COW `NORM` RoPE**: `inspect_mmproj_gguf` / `discover_compatible_mmproj` read `clip.projector_type` with fallback to `clip.vision.projector_type`, treat `image_min_pixels` as optional (`Option<u32>`), honor `spatial_merge_size`, allow `F32` on `mm.patch_merger.weight`, and allow `F16` 2D `.weight` fallback strictly when `ne[0] % 32 != 0` inside `Q8_0` `mmproj` checkpoints (`4304`-wide `ffn_down.weight`). `hub.rs` delegates `dfly` drafter exclusion to `blocks::gguf::is_dfly_filename_hint` (keeping `dfly-*.gguf` out of backbone variant lists and `common_dash_prefix_len`) and selectively skips drafter download under `--no-speculative`. `gguf_tokenizer.rs` includes `tekken-num3` (`ignore_merges = true`, `default_add_bos = true`). For `_unpermute_for_rope` `NORM` adjacent-pair Q/K architectures (`nemochonk` `pixtral` and `muse-glimmer` text + ViT), dispatch `NORM` RoPE or permute activations in registers/scratch so `MAP_PRIVATE` weight pages sustain `0` COW dirty pages.
   - **100%-fit zero-copy `MAP_PRIVATE` GGUF residency**: promote fitting `Auto` GGUF checkpoints directly to `FullResident` (guarded by `device.max_buffer_length()`), avoiding anonymous `MoeSlotPool` duplication and per-layer GPU->CPU syncs while keeping `RawSplit` streaming active whenever `slots < num_experts`.
   - **HF Hub snapshot symlink canonicalization**: preserve `.gguf` symlink filenames (`snapshots/<sha>/<variant>/*-00001-of-00002.gguf -> ../../../blobs/<hash>`) by canonicalizing only the parent directory in CLI, `launchd`, and `tools/bench` loaders so `.gguf` extensions and split-shard discovery never break.
   - **Embedded GGUF Jinja `enable_thinking is undefined` & `Off` contract**: omit `enable_thinking` and `reasoning_effort` keys from the Jinja context when `None` (never pass JSON `null`, which breaks `is undefined`), and represent `ReasoningEffort::Off` as `enable_thinking = false` with `reasoning_effort` omitted when templates reject `'off'`.
   - **Safetensors**: load contiguous safetensors tensors via page-aligned `mmap` + `Device::buffer_zero_copy_readonly` (`MTLResourceOptions::HazardTrackingModeUntracked`) **only when** the shard's GPU weight offsets satisfy Metal's alignment contract (`16 B` for packed/vectorized weights, `4 B` for scales/biases) and zero-copyable GPU bytes outweigh unaligned + host-only table bytes.
   - Never assume `data_base % 16 == 0`, and **never** retain a whole-shard zero-copy `MTLBuffer` alongside copied tensors (prevents `2×` UMA double-residency). When a GPU-weight shard cannot safely use zero-copy `mmap` (misaligned offsets or `mmap`/zero-copy failure), **fall back to aligned memory loading** (`F_NOCACHE` `pread` into fresh aligned Metal buffers, dropping any temporary shard mapping after upload) and **emit a `genie: warning:` log** naming the shard and reason.
   - Enforce the same alignment contract on all sub-buffer views (`buffer_view` / row slices) with aligned copy fallback, and include a synthetic `data_base % 16 == 8` shard regression test in `tests/parity.rs`.
   - Keep `unsafe` confined to a tiny vetted `mmap` module; mark the rest of the crate `#![forbid(unsafe_code)]`.
3. **Universal pre-sanitized norm rule**:
   - For any architecture whose HF definition uses zero-centered `(1 + w)` RMSNorms, never add `+1.0` unconditionally. Return the shared `blocks::NormWeightCentering` from a structural layout detector (`norm_weight_centering()`) mirroring upstream `sanitize()` markers (tensor prefix/shape/layout, not `config.json`), emit a load-time sanity warning via `blocks::norm_weight_centering_warning` if sampled multi-layer norm means contradict the detected convention, and cover both raw zero-centered and pre-sanitized one-centered layouts in `tests/parity.rs`.
   - **Per-class GGUF `OneCentered` RMSNorm validation**: GGUF RMSNorm weights across `hy_v4_flash`, `hy_v4_next_dfly`, `nemochonk`, and `muse-glimmer` are `OneCentered` (`load_shift = 0.0`), but must be validated per tensor class rather than with a blanket `signed_mean > 0.25` check: `SmallPositivePreNorm` (`mean in [0.010, 4.0]`, `pos_frac >= 0.90`) for damped early pre-norms, `WidePositiveScale` (`mean in [0.25, 25.0]`) for high-magnitude routed norms, `SignedHighMagnitude` (`|mean| in [0.50, 10.0]`) for mixed-sign `output_norm.weight`, and `UnitScalePositive` (`mean in [0.35, 8.0]`) for standard post/sandwich norms.
4. Support per-module mixed precision (`Q4G64`, `Q5G64`, `Q6G64`, `Q8G64`, `BF16`, `F32`) and fail fast on missing tensors, shape mismatches, or unsupported quantization modes.
   - **Mixed-precision fast-path & `SLOW PATH` comment guardrail**: real dynamic checkpoints (e.g., `4bit-dynamic` with `Q4` routed experts and `Q6`/`Q8`/`BF16` dense/HC/`lm_head`) MUST NOT silently fall off batched/fused fast paths that were originally gated on `MxuQ4`. Decouple scheduling fast paths (`batched8` recurrence, sibling activation sharing, MoE overlap) from `MxuQ4` wherever possible, stream-repack `Q6G64`/`Q8G64` weights into 64-col planar tiles per layer (releasing each source buffer immediately with a UMA-guarded zero-copy fallback) for `W8A8`/`W6A8` & sibling TensorOps prefill, and annotate every remaining unoptimized/fallback branch in `crates/models/<arch>/` with an explicit `// SLOW PATH (...):` comment naming the triggering format/shape, the cost (extra dispatches/copies/conversions), and the fast path that supersedes it.
5. For oversized MoE checkpoints (`> 50 GiB` resident or `total_expert_bytes > expert_budget_bytes`) and NVMe lookup tables:
   - Never `mmap` external NVMe tables (`engram-store.json` or GGUF `per_layer_token_embd.weight`) into UMA; read via `O_RDONLY` + `F_NOCACHE` + `F_RDAHEAD = 0` `pread` (preferring **one independent file descriptor per worker thread** (`16` `fd`s for `QD = 16`, `+13.7%` IOPS and `2.36×` lower `p99` by avoiding XNU `fileproc` lock contention)) + bounded pre-faulted host LRU + cross-chunk async read-ahead (launching chunk `k + 1` prefetch when chunk `k` submits to GPU), and opt mid-graph table host steps into bounded `HostStepGpuMode::Awake` (`host_step_awake_spin`) to prevent GPU DVFS sleep spikes.
   - When an external quantized lookup table splits `(weight, scales, biases)` across 3 tensors, persist a validated single-`pread` packed row cache under `$GENIE_CACHE_DIR/weights-cache/<weights_key>/` (symmetric with `prefix-cache/`) using **bulk sequential `65,536`-row segment reads** (`3` syscalls/chunk — NEVER per-row `F_NOCACHE` `pread` loops, which stall multi-GiB builds to `~1.4 MB/s`).
   - When `switch_mlp.gate_up_proj` is split-halves (`[0..I, I..2I]`), de-split per expert via `F_NOCACHE` `pread` into private GPU Metal buffers rather than duplicating `50+ GiB` in OS page cache.
   - Skip redundant full-checkpoint startup SHA-256 hashing for process-local prefix caches (saves `~105 s` startup I/O on large checkpoints).
   - Integrate `MoeSlotPool` and `MetalIoTransport` ([`references/speculative_and_streaming.md`](./references/speculative_and_streaming.md)).

### Phase 3 — Exact `M = 1` Forward Pass & Layer-by-Layer Oracle Parity
Read [`references/parity_and_verification.md`](./references/parity_and_verification.md).
1. Build the simplest exact `M = 1` decode path first (`fp32` residual stream, `fp32` RMSNorm, `fp32` recurrent states).
2. Compare layer-by-layer hidden states (embedding, post-attn, post-MLP/MoE, final logits) against an independent reference (Python `mlx`/`transformers` or FP64 CPU oracle) on deterministic prompts.
3. Gate: **`100.0%` greedy token agreement (`temp = 0`) across short + long + edge prompts before writing any fused/batched/prefill optimization**.

### Phase 4 — Batched Prefill, Paged KV, Radix Prefix Cache & SSD Cold Tier
1. Add chunked prefill with `LogitMode::LastRowPerLane` (avoid `[T, V]` `lm_head` waste) and reuse `x_half` / `x_i8` across sibling projections (for **both** verify `rows <= 32` and prefill `rows > 32`, respecting `q4_tensor_padded_rows(rows)` zero-padding for `rows > 32`).
   - **Typed activation-layout & BF16 inter-op discipline**: never pass a bare `&Buffer` + `bool` across fused epilogues and linear consumers. Always use strongly typed activation views (`F32Act`, `RawF16Act`, `RawBf16Act`, `MxuF16G64Act`, `W4A8Int8Act`) with vector offset alignment checks; keep multi-stream residuals and recurrent states strictly in FP32 while moving inter-op prefill activations (`normed`, `mixed`, `branch`, `GDN`, `MoE`) onto `RawBf16Act` (single-output `hc_inject_scale_add_rmsnorm_bf16` cuts HC DRAM traffic `-30%`).
   - **Block-sparse `_r8` tile union & demand-paged KV**: for block-sparse attention architectures (QSA/DSA/NSA), route `rows >= 8` prefill through 8-row tile-union kernels (`block_sparse_gqa_tensor_hd256_{int8,bf16}_r8`, preserving exact `M_tok = 1` per-row masking) and back variable-length session caches with demand-paged `PagedArenaPool` + opt-in unattached `MTLResidencySet` (`10s` heartbeat) instead of monolithic doubling buffers (eliminating `65K → 131K` reallocation cliffs).
   - **Single-encoder & direct-KV discipline**: avoid per-layer GPU→CPU readback syncs inside the forward loop (splitting one step into `N` `Encoder::finish()` boundaries destroys lookahead overlap and adds multi-ms launch overhead on small projections), and never materialize `O(KV)` full-sequence FP32 scratch buffers per step when KV is stored in `Bf16`/`Int8` (read compressed KV directly in attention kernels or gather only selected sparse blocks).
2. Back attention with `KvPagePool` (`page_size = 32`, `Bf16` default + optional `Int8`), copy-on-write tail pages, and `O(1)` SWA page reclamation (`Arc<PhysicalPage>` without holding long-lived `PrefixLease` locks).
3. Capture compact checkpoints for any non-KV state (GDN recurrent state, ShortConv lags, hyper-connection/MLA/DSA state) at **both** periodic aligned strides and turn/LCP boundaries (so single-turn tail-appended `cached` workloads reuse prior prefixes instead of rebuilding from token `0`); verify `100.0%` greedy parity between cold prefill and prefix-cache replay.
4. **Wire SSD Cold Tier (`cache::cold::ColdTier`)**: provide a versioned, bounds-checked `to_bytes`/`from_bytes` codec for the architecture's prefix pages/checkpoints, scope the on-disk directory by deterministic `NamespaceDigest` over `(model, weights, layout, salt)`, honor `cold_dir_optional` fallback and `--no-prefix-cache-cold` / `--prefix-cache-disk-quota`, report `PrefixCacheSummary.cold_tier`, perform bounded first-turn adopt polling strictly outside decode, flush cleanly on `Drop`, and verify hot-eviction restore parity, corrupt-record fail-open, and restart recovery.
   - **Geometry-derived hot-budget guardrail**: never size the cold-tier hot RAM ceiling from a hardcoded byte constant estimated from KV alone. Compute exact full-context checkpoint size from actual tensor geometry (`KV + indexer raw/pooled keys + recurrent state + drafter KV ring`) and budget for `(max_concurrency + 1)` active/returning conversations bounded strictly by post-weight UMA headroom (`uma_remaining / 4`), preventing synchronous SSD reload thrashing at long context.

### Phase 5 — Continuous Batching, Engine & Multi-Protocol Server Wiring
Wire all user-facing boundaries listed in [`references/architecture_touchpoints.md`](./references/architecture_touchpoints.md):
- Auto-detection & UMA auto-context (`crates/genie/src/main.rs`) + single-line startup summary (`crates/engine/src/startup_log.rs`).
- Resident engine runner (`crates/engine/`) with EWMA dynamic chunked prefill, balanced tail splitting, SRPT + aging, LPM scheduling, and macOS VM pressure guard.
- OpenAI Chat Completions, OpenAI Responses, and Anthropic Messages protocol support (`crates/server/`), including thinking boundaries (`crates/engine/src/thinking.rs`), tool-call parsing (`crates/server/src/parsers/`), and vision URL planning (`crates/vision/`).

### Phase 6 — Speculative Decoding & Oversized Streaming
Read [`references/speculative_and_streaming.md`](./references/speculative_and_streaming.md):
- Unify CLI and auto-discovery behind `--speculative*` (`--no-speculative`, `GENIE_SPEC_FORCE=1`) and `discover_model_speculator` (`<model>/speculator/` -> safe relative `config.json` `speculative_config.model` -> `<model>/dflash2/` -> `<model>/dfly/`), enforcing canonical path containment and non-empty direct-child `.safetensors` validation fail-open gated by UMA headroom; never introduce model-branded CLI flags.
- Verify `genie plan` UMA budgeting accounts for active drafters vs `LookupIndex` fallback (`has_drafter`) and does not double-count or invert drafter RAM.
- Verify target hidden-state normalization (`h_{a-1}` post-`model.norm` vs pre-norm), optional tensors (`confidence_head`), KV/indexer taps, tree/block verification, rollback safety, and `required_<model>_kernels()` coverage across both target and drafter formats.
- **Capability-driven multi-lane tree & calibration guardrail (anti-fossilization)**: NEVER hardcode `lane_count <= 2` in `crates/engine` resident loops or write 2-slot `sess0`/`sess1`-only startup warmups. Gate multi-lane speculative tree verification from actual loaded `batched8` tree kernel capability (e.g. up to `8` lanes when batched tree GDN/attention/compaction kernels exist), ensure linear-chain lanes still stay on `batched8` when `tree_anc_masks` is absent, calibrate `seed_hardware_step_costs` across `c ∈ {1, 2, 4}` (bounded by `max_concurrency`, releasing temporary sessions after warmup), and keep `VerifyCostRegime` cutoffs (`w4a8_cutoff`) derived from real kernel dispatch boundaries.
- Verify **`100.0%` greedy parity** between baseline and speculative decode across single-stream and concurrent lanes.

### Phase 7 — Converter, Anti-Collapse Eval, Verification Gates, Docs Alignment & Living KB
1. **Converter (`tools/convert/`) & Portable Tokenizer/Card Packaging**:
   - Add mixed-precision manifest/preset + AWQ calibration compatibility if converting from BF16, and wire `--preserve-sensitive <gates|sensitive|trunk|non-expert>` rules in the model adapter (refusing `non-expert` on dense architectures).
   - For `tiktoken.model`-only sources, synthesize a portable Hugging Face `tokenizer.json` (`ignore_merges: true`, preserving non-monotone BPE merges), strip `"auto_map"` and `{% generation %}` tags, and emit a pure-Jinja2 `chat_template.jinja` fallback when both `chat_template.jinja` and `tokenizer_config.json["chat_template"]` are absent. Verify live with `transformers.AutoTokenizer.from_pretrained(out_dir, trust_remote_code=False)` that **both** tokenization (`0` mismatches) and `tok.chat_template` work out of the box.
   - When converting from a pre-downloaded local snapshot directory, pass `--source-repo OWNER/NAME` and `--speculator-source-repo OWNER/NAME` so the generated checkpoint `README.md` emits `base_model`, `base_model_relation: quantized`, clickable Hugging Face links, license, and `--preserve-sensitive` override details. Run `tools/convert validate` (`0` findings) before any benchmark or upload.
2. **Domain Quality & Anti-Collapse A/B Evaluation (`tools/bench/`)**:
   - Never rely solely on greedy token parity (`temp = 0`) to clear a quantized checkpoint for publication. Run time-bounded generic eval suites (`seceval`, `humaneval`, `math500`, `aime2024` via `--eval-duration` + `--eval-drain-timeout` + fixed `--eval-seed`) on domain-matched strengths against an `8bit-dynamic` reference baseline, comparing **paired `item_id` intersection deltas**, `repetition_collapse_count`, and `truncated_thinking_count`.
   - If `4bit-dynamic` or `5bit-dynamic` exhibits repetition collapse or domain degradation (especially on post-trained/merged-LoRA checkpoints), run `--preserve-sensitive` A/B sweeps (`gates` / `trunk`) and verify both quality recovery and speed before proposing upload candidates.
3. **Verification (`tools/verify/`)**: add deterministic GPU kernel suite(s) vs FP64/FP32 reference + negative control (`make verify` and `make verify negative-control`).
4. **Benchmarks & Attribution (`tools/bench/` + `crates/metal/src/attribution.rs`)**:
   - Register every newly added or dispatched kernel in `crates/metal/src/attribution.rs` under its true `KernelFamily` (with unit test coverage) so `Other` or `GatedDelta` never hides matmul or attention hotspots.
   - Immediately after Rung 3 live parity passes (and on every mixed-precision dynamic / `--preserve-sensitive` variant, including `Q5G64`/`Q8G64` and `BF16`-trunk paths), run `GENIE_TRACE_ATTRIBUTION=kernel:<path>` across `c=1` decode/verify, `c=4` concurrent verify, and `>= 1K` prefill on **both** Apple10 (M5 Max) and Apple8 (M2 Ultra) when available. Audit for: (a) unexpected `SLOW PATH`, `Q4`-only fast paths missing `Q5G64`/`Q8G64` (`PackedPleTable` / `PleGpuSlab` / `1-sync`), or legacy TG-SRAM / VGPR-spilling loops, (b) redundant per-leg `f32_to_f16` dispatches, and (c) threadgroup-starved narrow-N projections (`ceil(N / BN) < gpu_cores`) or missing Apple8 `M = 9..=64` indirect tiled verify routing.
   - Add `tools/bench/` catalog entry (prefill, decode, multiturn prefix cache, concurrent, optional vision & speculative arms).
5. **Mandatory Documentation Alignment & Idiot-Proofing Gate (Before Shipping / Committing)**:
   - Actively audit and update every touched surface's documentation in the same change so CLI flags, presets, eval suites, and dataset provenance never drift from code:
     - `tools/convert/README.md` & `docs/convert.md` — new model manifests/adapters, presets, `--preserve-sensitive`, `--source-repo` / `--speculator-source-repo`, `upload` subcommand, tokenizer/`chat_template.jinja` synthesis.
     - `tools/bench/README.md` & `docs/bench.md` — supported performance & accuracy eval suites (`seceval`, `humaneval`, `math500`, `aime2024`), upstream dataset sources + pinned commit SHAs + SHA-256 verification, `--eval-*` time-bounding/sandbox flags, paired intersection reporting.
     - `docs/models.md`, `docs/serve.md`, & CLI `--help` — Apple Silicon UMA tier recommendations, per-model execution runbooks, new serve/plan/speculative discovery rules, and capability flags.
     - Generated checkpoint `README.md` — verify `base_model`, `base_model_relation: quantized`, `preserve-sensitive` details, bundled `speculator/`, and zero host paths or secrets before any Hub upload.
6. **Final Gates**:
   - `make build metallib` (zero-warning rebuild + `hack/lib/verify-metallib.py` dual-tier validation)
   - `make lint` (`cargo fmt`, `cargo clippy --workspace --all-targets -- -D warnings`, metallib gate, `verify-specs.py`)
   - `make test`
   - `make verify && make verify negative-control && make verify roofline && make verify roofline-negative-control`
7. **Living KB Back-Propagation**: record every new hardware-verified Metal kernel finding, tile sweep, SDK gotcha, or refutation into `.agents/skills/genie-metal-kernels-overview/`.
