# Speculative Decoders and Oversized MoE / NVMe Streaming

## 1. Speculative Decoder Patterns in Genie

Genie supports fail-open auto-discovery of bundled drafters (`--no-speculative` disables; `GENIE_SPEC_FORCE=1` bypasses the UMA headroom gate). Map a new model's drafter to the right mechanism:

| Drafter Family | Examples | Target Coupling & Key Mechanics |
| --- | --- | --- |
| **DFlash2** (`crates/models/dflash2`) | `Qwen3.8-27B`, `Inkling-2-Mini` (`BF16` / `FP8` / `uzu` 4-bit Weaver) | Independent lightweight block-diffusion drafter (`block = 8` or `16`); taps selected target hidden states (`target_layer_ids`), runs block-causal/parallel draft attention + shared `lm_head`, verified via equal-width best-first tree (`crates/spec/src/tree.rs`) with online sparse-MoE `VerifyBudget`. |
| **Native MTP** (`mtp.*`) | `Qwen3.5` / `Qwen3.8` checkpoints with `mtp.*` tensors | Single-layer autoregressive head embedded inside the target checkpoint; auto-activates as fallback when no external speculator is present. |
| **DFly2** (`hy_v4_flash_dfly`, `dfly/`) | `Hy4-flash` (`block_size = 6`, `5` hidden layers, `0.44 GiB`) | Block-diffusion drafter with **slot-0 MTP fusion** (`mtp_fusion: "slot0"`, `eh_proj` + `enorm`/`hnorm` + `gate`), **hidden correction MLP** (`hidden_correction.{gate,up,down}_proj`), and **direct reuse of target KV & sparse-attention index layers** (`target_kv_layers`, `target_index_layer`, `target_index_topk = 2048`). |

### Speculator Bring-Up Checklist
1. **Contract check at load time**: validate `hidden_size`, `vocab_size`, `mask_token_id`, `block_size`, and every `target_layer_id` / `target_kv_layers` index against the loaded target model before admitting the drafter.
2. **Rollback invariant**: unaccepted draft tokens MUST leave KV page tables, SWA rings, GDN/ShortConv states, sparse indexers, and `MoeSlotPool` pins completely clean (zero leaked pages or slots).
3. **Sync budget**: target `<= 2` CPU-GPU synchronizations per speculative round (draft logits + target verify accept) and reuse drafter KV prefix across rounds.
4. **Parity invariant**: `temperature = 0` greedy output with speculation enabled MUST match baseline `100.0%` token-for-token.

## 2. Oversized Sparse MoE & NVMe-Streamed Table Patterns

When a checkpoint's weights exceed Apple Silicon's usable UMA (`min(recommendedMaxWorkingSetSize, 0.75 * total_uma_bytes)`), partition tensors into three tiers:

1. **Always-Resident Tier (GPU UMA)**: embeddings, norms, attention projections, routers, shared experts, loop/HC controllers, KV page pool, and admitted speculator.
2. **Bounded GPU Residency Pool (`MoeSlotPool` + `MetalIoTransport`)**:
   - Routed MoE experts (`Q4G64`/`Q5G64`/`Q6G64`/`Q8G64`/`BF16`) stay in fixed per-layer GPU slot buffers indexed by `slot_table[expert_id] -> slot | SLOT_ABSENT`.
   - Resident hits execute immediately on GPU while misses DMA directly from safetensors shards via `MTLIOCommandQueue` + `MTLSharedEvent` (with `F_NOCACHE` `PreadTransport` fallback).
   - Protect hot decode experts from long prefill scans with S3-FIFO/Clock eviction, weight layer budgets by visit frequency (`LoopSchedule::expert_residency_order()`), and wave-split prefill misses when `unique_misses > layer_slots`.
   - Zero overhead when `total_expert_bytes <= expert_budget_bytes` (`FullResident` fast path).
3. **NVMe Row-Streamed Lookup Tier (e.g. Engram `engram-store.json`)**:
   - Massive n-gram / memory tables (`100+ GiB` BF16/FP8) that are indexed sparsely per token (e.g. `8` hash heads × `2–3` n-gram orders per token) MUST NEVER be mapped resident into UMA.
   - Read only the exact hashed row byte spans per token via `MetalIoTransport` / `F_NOCACHE` `pread` (optionally fronted by a small bounded hot-row LRU cache) directly into a tiny per-step GPU staging buffer.
