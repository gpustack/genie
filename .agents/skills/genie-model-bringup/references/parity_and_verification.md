# Numerical Parity, Verification, and Benchmark Gates

## 1. Mandatory Staged Correctness Ladder

Never jump straight to fused prefill or speculative decoding. Pass each rung in order:

1. **Rung 1 — Isolated Operator Parity (`cargo test -p metal`)**:
   - Every new Metal kernel must have a deterministic GPU unit test compared against an **exact FP64 (or FP32) CPU reference** covering:
     - Aligned shapes **and** unaligned tail dimensions (non-multiple of tile/group size).
     - Edge inputs: zeros, negative values, subnormals, large magnitudes (`hsat` FP16 saturation bounds `±65504.0`).
     - A **negative control** proving perturbed weights/inputs/metadata fail the check immediately.
2. **Rung 2 — Layer-by-Layer Forward Parity (`M = 1`)**:
   - Run an independent reference (`mlx`, `transformers`, or FP64 CPU reference) on 1–3 deterministic prompts and compare at layer checkpoints:
     - Token embedding output (`max_abs <= 1e-4` for BF16/F32).
     - Layer 0 post-attention, post-MLP/MoE, and residual stream (`cos_sim >= 0.9999`).
     - Final logits top-1 token and top-5 ordering.
   - Common silent divergence sources to check immediately:
     - **Pre-sanitized vs zero-centered norm weights (`w` vs `1 + w`)**: `config.json` does not encode whether `mlx_lm.convert`'s `sanitize()` already pre-folded `+1.0` into zero-centered RMSNorm weights (observed across publishers on Qwen3.5/3.8 and Qwen4, whereas raw HF and `mlx-vlm` flat exports keep `w`). Sample `*norm*.weight` means in Phase 0 (`inspect_hf_model.py`), gate `+1.0` on structural layout markers, warn on load-time mean mismatch, and verify both layouts in `tests/parity.rs` plus an early 32-token live checkpoint smoke test.
     - **Unaligned safetensors offsets (`data_base % 16 != 0`)**: real checkpoints routinely have `data_base % 16 ∈ {2, 4, 7, 8, 9}`. Every model's `tests/parity.rs` must include an unaligned `mod 16 == 8` fixture verifying aligned memory-load fallback (with warning log and zero double-residency) matches the CPU reference.
     - Residual stream or RMSNorm accidentally truncated to FP16/BF16 (must stay FP32!).
     - Router gate or low-rank loop/HC projections truncated to FP16 (check discrete top-k expert IDs match 100%).
     - Interleaved vs half-split RoPE / MRoPE (`mrope_interleaved: true` vs `false`), attention scale (`1/sqrt(d)` vs custom), `qk_norm`, `learnable_sink`, or `swiglu_limit` / softcap order (`ClampedSwiGlu` NaN-preserving ternary bounds).
     - Quantization packing order (`U32` MLX little-endian affine `w * scale + bias`, `group_size = 64`), **signed/negative affine `scales`** (valid in MLX checkpoints), and **split-halves `[0..I, I..2I]` vs row-interleaved `[g0, u0, ...]` `switch_mlp.gate_up_proj`** (check Layer 1 empirically; de-split via `F_NOCACHE` `pread` per expert).
     - Vision adapter differences: unused `position_embedding` CLS row 0 (`128^2 + 1`), PyTorch `align_corners=False` `scale_factor=(g+0.1)/edge` bilinear resampling, MLX NHWC vs PyTorch NCHW Conv2d layout, ViT `GELU(tanh)` vs adapter `GELU(erf)`, and vision-token masking for external Engram tables.
     - Speculator tap & normalization differences: check optional `confidence_head` presence, raw vs sigmoid `mtp_fusion.gate` tensor stats, and whether target `h_{a-1}` taps **post-`model.norm`** vs pre-norm (`tau = 4.80` vs `4.02` tokens/step empirical delta).
     - GGUF & `deepseek41`-family parity invariants (verified against `llama.cpp`):
       - `PreClampedSwiGlu` (`ggml_swiglu_clamp`, clamping `gate` **before** `silu`: `silu(min(gate, L)) * clamp(up, -L, L)`, `act_kind == 3`) applies to **both** routed and shared experts — distinct from `ClampedSwiGlu` (`act_kind == 2`).
       - Single-head `K == V` (with trailing interleaved YaRN RoPE, canceled `attn_factor = 1 / (1 + 0.1 * ln(1 / freq_scale))`, `precise::pow`/`precise::log`), **no** post-`attn_q_b` `q_norm`, and mandatory post-MHA inverse-RoPE (`ggml_rope_ext_back`) before grouped `o_lora`.
       - Simultaneous SWA (`sliding_window = 128`) + compressed KV (`n_visible = (pos_q + 1) / ratio`) attendance with **no** handoff exclusion (`attn_compressor_gate.weight` exists on `ratio > 1` layers and is absent on `ratio == 1`).
       - Two-level DSA Indexer: `cand_pin = +1e30f` on the newest partial block before `top_k`, no Hadamard rotation, `-0.0f -> +0.0f` bit-canonical radix keys, and `indexer.proj` scaled by `1 / sqrt(idx_key_len * idx_n_head)` with **no softmax**.
       - MoE router `sqrt(softplus(logits))` with `exp_probs_b.bias` (exact GGUF name, no `ffn_` prefix; also note `attn_kv_a_norm.weight`) added **after** `sqrt(softplus)`, optional `noaux_tc` group top-2 selection, and **`1e-20f`** normalization denominator (never clamped to `F16` min-normal `6.1035e-5`).
       - Lagged-`pre_prev` 4-stream Sinkhorn-20 mHC (`il == 0` uses stream `0` slice; `attn` uses `prev_ffn_mix.pre`, `ffn` uses current `attn_mix.pre`; `hc_eps = 1e-6f`; DSpark taps placed after `build_engram` and before `hc_attn_pre`).
       - Direct 24-head (`(max_ngram - 1) * heads_per_ngram`) `IQ4_NL` Engram (`144 B/row`, `CascadeBlocked` rolling XOR hash with `ple.layer_multipliers`/`head_offsets`/`head_vocab_sizes`, unweighted `eps = 1e-20` RMSNorm, pre-folded `engram_gate.weight`, no `lookup_norm`, no `Conv1d`).
3. **Rung 3 — End-to-End `M = 1` Greedy Parity (`temperature = 0`)**:
   - Compare 64–128 generated tokens against the reference engine on identical tokenized prompts.
   - Target: **`100.0%` greedy prefix match** on factory (`bf16` KV / `bf16` act) mode.
4. **Rung 4 — Prefill, Prefix-Cache, Concurrency & Speculative Parity**:
   - **Prefill vs token-by-token**: chunked prefill (`M = 64, 512, 2048`) must produce the exact same greedy continuation as sequential `M = 1` steps.
   - **Cold vs Radix prefix replay & SSD Cold Tier**: 0% / 20% / 50% / 80% multi-turn prefix reuse must match cold greedy output `100.0%` (including SWA/ShortConv/GDN/MLA/DSA checkpoint restore). Also verify SSD `ColdTier` end-to-end: (a) hot eviction + cold restore greedy parity, (b) corrupt cold record (outer CRC or inner codec) fail-open without panics, (c) restart recovery across `Drop` + reopen, and (d) zero disk state when `--no-prefix-cache-cold` is set.
   - **Plain vs Speculative (`+dflash2` / `+mtp` / `+dfly2`)**: greedy output must match `100.0%` across single-stream (`1×`) and multi-lane (`2×/4×/8×`) verification and rollback.
   - **FullResident vs Streamed MoE**: under tight synthetic caps (`GENIE_EXPERT_CACHE_BYTES` at `50%`, `25%`, and `slots == top_k`), greedy output must match `FullResident` `100.0%`.

## 2. Profiling & Optimization Discipline (Only After Rung 3 Passes)

1. Capture real GPU phase attribution first (`GENIE_TRACE_ATTRIBUTION=split:<path>` and `kernel:<path>` on both short `~512` and long `~16K` prompts) after confirming every dispatched kernel is registered under its true `KernelFamily` in `crates/metal/src/attribution.rs` (watch for matmul/attention kernels leaking into `Other` or shared codecs inflating `GatedDelta`).
2. Eliminate structural dispatch & bandwidth anti-patterns before micro-tuning:
   - Never split a single forward across `N` `Encoder::finish()` boundaries via per-layer GPU→CPU readbacks (move top-k / block-selection onto GPU).
   - Never run `O(KV)` full-sequence KV dequantization to FP32 scratch per step when KV is stored in `Bf16`/`Int8` (read compressed KV directly in attention or gather only selected blocks).
3. Classify each hotspot by Roofline `M_ridge(W, A)` (`genie-metal-kernels-overview/references/common/bitwidth_aware_tiling.md`):
   - `M = 1` decode → DRAM bandwidth bound (`90–98%` of chip peak BW; minimize barriers and TG SRAM).
   - `M = 2..16` verify → transition regime (watch wave quantization and SLC residency; avoid unnecessary TG staging when working set fits SLC).
   - `M >= 64` prefill → compute/TensorOps bound (maximize `BM × BN` tile reuse, fuse epilogues, reuse converted activations across sibling projections).
3. Verify on **both** target Apple Silicon tiers when available (Apple10 Metal 4 TensorOps + Apple8 half-MMA fallback).
4. Back-propagate every verified speedup **and every refuted optimization (with its re-evaluation trigger)** into `.agents/skills/genie-metal-kernels-overview/`.

## 3. Mandatory Merge Gates

```sh
make build metallib  # rebuild genie*.metallib with zero warnings + verify dual-tier sidecars
make lint            # cargo fmt, clippy -D warnings, metallib gate, verify-specs.py
make test            # workspace CPU & harness tests
make verify          # all 19 shipped Metal GPU kernel suites
make verify gate     # confirms negative controls are rejected
```
