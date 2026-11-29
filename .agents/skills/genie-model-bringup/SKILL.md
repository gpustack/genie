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
2. Exact safetensors tensor naming, outer shapes, fused vs split projections (`w13`/`gate_up_proj` vs `gate_proj`+`up_proj`), and per-tensor quantization map (`bits ∈ {4,5,6,8}`, `group_size = 64`, `BF16`/`F32`).
3. Memory footprint breakdown: non-expert trunk bytes, routed MoE expert bytes, external NVMe lookup tables (if any), and bundled speculator bytes (`DFlash2` / `MTP` / `DFly2`).

### Phase 1 — Reuse Audit & Two-Tier Ownership Classification
Read [`references/architecture_touchpoints.md`](./references/architecture_touchpoints.md) and `.agents/skills/genie-metal-kernels-overview/references/common/kernel_generality_and_blast_radius.md`:
- **Reuse first**: check `crates/models/blocks` (`moe`, `swa`, `shortconv`, `looped`, `attn_res`), `crates/metal` (`linear_dispatch`, `nn_moe_grouped`, `nn_attn_paged`, `nn_gdn`, `nn_mrope`, `nn_vision`, `nn_state_codec`), `crates/cache` (`KvPagePool`, `RadixCache`), and `crates/spec` (`TreeSpec`, `VerifyBudget`, `BlockLoop`).
- **Two-tier ownership**:
  - `crates/metal` & `crates/models/blocks`: strictly model-agnostic, shape-parameterized primitives (no model brand names; additive shape-gated variants only).
  - `crates/models/<arch>/`: model-specific config parsing, weight loading, custom glue kernels, loop/layer orchestration, and chat/vision framing.
- Write a self-contained KEP spec in `specs/yyyy-MM-dd-<slug>.md` and validate it with `python3 hack/lib/verify-specs.py`.

### Phase 2 — Config, Tokenizer, Chat Framing & Zero-Copy Weight Loader
1. Parse `config.json` and `generation_config.json` with strict validation; preserve wire-frozen external keys using `#[serde(rename = "...")]`.
2. Load contiguous safetensors tensors via page-aligned `mmap` + `Device::buffer_zero_copy_readonly` (`MTLResourceOptions::HazardTrackingModeUntracked`). Keep `unsafe` confined to a tiny vetted `mmap` module; mark the rest of the crate `#![forbid(unsafe_code)]`.
3. Support per-module mixed precision (`Q4G64`, `Q5G64`, `Q6G64`, `Q8G64`, `BF16`, `F32`) and fail fast on missing tensors, shape mismatches, or unsupported quantization modes.
4. For oversized MoE models (`total_expert_bytes > expert_budget_bytes`) or NVMe lookup tables, integrate `MoeSlotPool` and `MetalIoTransport` ([`references/speculative_and_streaming.md`](./references/speculative_and_streaming.md)).

### Phase 3 — Exact `M = 1` Forward Pass & Layer-by-Layer Oracle Parity
Read [`references/parity_and_verification.md`](./references/parity_and_verification.md).
1. Build the simplest exact `M = 1` decode path first (`fp32` residual stream, `fp32` RMSNorm, `fp32` recurrent states).
2. Compare layer-by-layer hidden states (embedding, post-attn, post-MLP/MoE, final logits) against an independent reference (Python `mlx`/`transformers` or FP64 CPU oracle) on deterministic prompts.
3. Gate: **`100.0%` greedy token agreement (`temp = 0`) across short + long + edge prompts before writing any fused/batched/prefill optimization**.

### Phase 4 — Batched Prefill, Paged KV & Radix Prefix Cache
1. Add chunked prefill with `LogitMode::LastRowPerLane` (avoid `[T, V]` `lm_head` waste) and reuse `x_half` / `x_i8` across sibling projections.
2. Back attention with `KvPagePool` (`page_size = 32`, `Bf16` default + optional `Int8`), copy-on-write tail pages, and `O(1)` SWA page reclamation (`Arc<PhysicalPage>` without holding long-lived `PrefixLease` locks).
3. Capture compact checkpoints for any non-KV state (GDN recurrent state, ShortConv lags, hyper-connection state) at turn boundaries and LCP anchors; verify `100.0%` greedy parity between cold prefill and prefix-cache replay.

### Phase 5 — Continuous Batching, Engine & Multi-Protocol Server Wiring
Wire all user-facing boundaries listed in [`references/architecture_touchpoints.md`](./references/architecture_touchpoints.md):
- Auto-detection & UMA auto-context (`crates/genie/src/main.rs`) + single-line startup summary (`crates/engine/src/startup_log.rs`).
- Resident engine runner (`crates/engine/`) with EWMA dynamic chunked prefill, balanced tail splitting, SRPT + aging, LPM scheduling, and macOS VM pressure guard.
- OpenAI Chat Completions, OpenAI Responses, and Anthropic Messages protocol support (`crates/server/`), including thinking boundaries (`crates/engine/src/thinking.rs`), tool-call parsing (`crates/server/src/parsers/`), and vision URL planning (`crates/vision/`).

### Phase 6 — Speculative Decoding & Oversized Streaming
Read [`references/speculative_and_streaming.md`](./references/speculative_and_streaming.md):
- Auto-discover `<model>/speculator/` or `<model>/dfly/` fail-open (gated by UMA headroom; `--no-speculative` disables; `GENIE_SPEC_FORCE=1` overrides gate).
- Wire target hidden-state / KV / indexer taps, verify tree/block execution, rollback safety, and online `VerifyBudget` for sparse MoE.
- Verify **`100.0%` greedy parity** between baseline and speculative decode across single-stream and concurrent lanes.

### Phase 7 — Converter, Verification Gates, Benchmarks & Living KB
1. **Converter (`tools/convert/`)**: add mixed-precision manifest/preset + AWQ calibration compatibility if converting from BF16.
2. **Verification (`tools/verify/`)**: add deterministic GPU kernel suite(s) vs FP64/FP32 reference + negative control (`make verify` and `make verify gate`).
3. **Benchmarks (`tools/bench/`)**: add catalog entry (prefill, decode, multiturn prefix cache, concurrent, optional vision & speculative arms) and test on both Apple10 (M5 Max) and Apple8 (M2 Ultra) when available.
4. **Final Gates**:
   - `make lint` (`cargo fmt`, `cargo clippy --workspace --all-targets -- -D warnings`, zero-warning metallib, `verify-specs.py`)
   - `make test`
   - `make verify && make verify gate`
5. **Living KB Back-Propagation**: record every new hardware-verified Metal kernel finding, tile sweep, SDK gotcha, or refutation into `.agents/skills/genie-metal-kernels-overview/`.
