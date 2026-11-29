# Speculative Decoders and Oversized MoE / NVMe Streaming

## 1. Speculative Decoder Patterns in Genie

Genie supports fail-open auto-discovery of bundled drafters (`--no-speculative` disables; `GENIE_SPEC_FORCE=1` bypasses the UMA headroom gate). Map a new model's drafter to the right mechanism:

| Drafter Family | Examples | Target Coupling & Key Mechanics |
| --- | --- | --- |
| **DFlash2** (`crates/models/dflash2`) | `Qwen3.8-27B`, `Inkling-2-Mini` (`BF16` / `FP8` / `uzu` 4-bit Weaver) | Independent lightweight block-diffusion drafter (`block = 8` or `16`); taps selected target hidden states (`target_layer_ids`), runs block-causal/parallel draft attention + shared `lm_head`, verified via equal-width best-first tree (`crates/spec/src/tree.rs`) with online sparse-MoE `VerifyBudget`. |
| **Native MTP** (`mtp.*`) | `Qwen3.5` / `Qwen3.8` checkpoints with `mtp.*` tensors | Single-layer autoregressive head embedded inside the target checkpoint; auto-activates as fallback when no external speculator is present. |
| **DFly2** (`hy_v4_flash_dfly`, `dfly/`) | `Hy4-flash` (`block_size = 6`, `5` hidden layers, `0.44 GiB`) | Block-diffusion drafter with **slot-0 MTP fusion** (`mtp_fusion: "slot0"`, `eh_proj` + `enorm`/`hnorm` + `gate`), **hidden correction MLP** (`hidden_correction.{gate,up,down}_proj`), and **direct reuse of target KV & sparse-attention index layers** (`target_kv_layers`, `target_index_layer`, `target_index_topk = 2048`). |

### Speculator Bring-Up Checklist
1. **Contract & optional-tensor checks at load time**: validate `hidden_size`, `vocab_size`, `mask_token_id`, `block_size`, and every `target_layer_id` / `target_kv_layers` index against the loaded target model before admitting the drafter. Treat optional tensors such as `confidence_head` gracefully (`Option<...>`, often absent in MLX checkpoints), inspect `mtp_fusion.gate` tensor distribution (raw elementwise multiplier vs sigmoid), and confirm empirically whether `h_{a-1}` comes from post-`model.norm` vs pre-norm (`4.80` vs `4.02` tokens/step empirical delta).
2. **Mixed-precision kernel registration**: explicitly include drafter quantization kernels in `required_<model>_kernels()` when target and drafter differ (e.g., `Q8G64` target + `Q4G64` drafter needs `Q4_ROW` / `Q4_SKINNY` / `Q4_DECODE_*`, avoiding a `6.0×` scalar `q4_matmul` regression from `45.5 ms` down to `7.6 ms`).
3. **Unified CLI & discovery**: wire bundled drafters through `--speculative*` (`--no-speculative`, `GENIE_SPEC_FORCE=1`) and `discover_model_speculator` (`<model>/speculator/` -> `config.json` `speculative_config.model` -> `<model>/dfly/`), never model-specific CLI flags.
4. **Rollback invariant**: unaccepted draft tokens MUST leave KV page tables, SWA rings, GDN/ShortConv states, sparse indexers, and `MoeSlotPool` pins completely clean (zero leaked pages or slots).
5. **Sync budget**: target `<= 2` CPU-GPU synchronizations per speculative round (draft logits + target verify accept) and reuse drafter KV prefix across rounds.
6. **Parity invariant**: `temperature = 0` greedy output with speculation enabled MUST match baseline `100.0%` token-for-token.

## 2. Oversized Sparse MoE, Split-Halves Loading & NVMe-Streamed Table Patterns

When a checkpoint's weights exceed Apple Silicon's usable UMA (`min(recommendedMaxWorkingSetSize, 0.75 * total_uma_bytes)`), or exceeds `~50 GiB` resident RAM:

1. **Always-Resident Tier (GPU UMA)**: embeddings, norms, attention projections, routers, shared experts, loop/HC controllers, KV page pool, and admitted speculator. Skip full-checkpoint startup SHA-256 hashing on process-local prefix caches (avoids `~105 s` startup I/O and OS page-cache pressure).
2. **Split-Halves MoE Loading (`50+ GiB` checkpoints)**: Verify on Layer 1 whether `switch_mlp.gate_up_proj` is stored as split halves `[0..I, I..2I]` rather than row-interleaved `[g0, u0, ...]`. When de-splitting into Genie's grouped MoE layout, read one expert/layer at a time with `O_RDONLY` + `F_NOCACHE` + `F_RDAHEAD = 0` `pread` and copy into private Metal buffers so the macOS VM page cache does not duplicate `50+ GiB` in host RAM.
3. **Bounded GPU Residency Pool (`MoeSlotPool` + `MetalIoTransport`)**:
   - Routed MoE experts (`Q4G64`/`Q5G64`/`Q6G64`/`Q8G64`/`BF16`) stay in fixed per-layer GPU slot buffers indexed by `slot_table[expert_id] -> slot | SLOT_ABSENT`.
   - Resident hits execute immediately on GPU while misses DMA directly from safetensors shards via `MTLIOCommandQueue` + `MTLSharedEvent` (with `F_NOCACHE` `PreadTransport` fallback).
   - Protect hot decode experts from long prefill scans with S3-FIFO/Clock eviction, weight layer budgets by visit frequency (`LoopSchedule::expert_residency_order()`), and wave-split prefill misses when `unique_misses > layer_slots`.
   - Zero overhead when `total_expert_bytes <= expert_budget_bytes` (`FullResident` fast path).
4. **NVMe Row-Streamed Lookup Tier (e.g. Engram `engram-store.json`)**:
   - Massive n-gram / memory tables (`100+ GiB` BF16/FP8) that are indexed sparsely per token (e.g. `8` hash heads × `2–3` n-gram orders per token) MUST NEVER be `mmap`'d into UMA and MUST be excluded from `probe_auto_context_input` GPU weight budgeting.
   - Read only the exact hashed row byte spans per token via `O_RDONLY` + `F_NOCACHE` + `F_RDAHEAD = 0` `pread` (fronted by a bounded host-RAM LRU cache + background prefetch) into a tiny per-step GPU staging buffer.
