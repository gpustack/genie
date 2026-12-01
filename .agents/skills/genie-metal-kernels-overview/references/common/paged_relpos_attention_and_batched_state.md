# Dual-Pool Paged RelPos Attention, O(1) SWA Reclamation & Multi-Lane ShortConv State

> One file per kernel mechanism, scheduling recipe, or GPU-family hardware trait.
> **Strictly model-agnostic**: describe workloads by tensor geometry `(M, N, K)`,
> sparsity `(E, top_k)`, precision `(W_bits, A_dtype)`, and layer structure — never by model brand.
> Target family: `common` (`apple7`–`apple10+`) · Metal: `metal3 | metal4`
> Status: `✅ Verified`

## Purpose
Achieve zero-copy multi-turn prefix sharing, O(1) sliding-window memory reclamation, and low-dispatch-overhead multi-lane execution for hybrid SWA + Global Relative-Position (RelPos) attention (`Bf16` and `Int8` KV pools) and 4-tap causal `ShortConv` state updates across `apple7`–`apple10+`.

## Hardware Fact & Roofline
1. **Multi-Lane Batched State & RelPos Split-KV Fusion (`40c` `apple10 / metal4`, `48` virtual visits, single-command-buffer GPU timestamps) `[MEASURED]`**:

| Mechanism / Phase (`48` visits) | Baseline Kernel(s) | Optimized Kernel(s) | `M = 1` Decode | `8×` Decode (`M = 8`) | `8×` Verify (`8 × 8`, `M = 64`) | `T = 512` Prefill Chunk |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **Multi-Lane `ShortConv` + `KV` Ring (`1..8` lanes)** | Per-lane `shortconv_f32` + `update_ring` + `swa_ring` | `shortconv_batched_f32` + `kv_prep_cache_batched_bf16` | **`1.27 → 1.08 ms`** (`-48` disps) | **`5.75 → 1.10 ms` (`5.23×`, `-1,728` disps)** | **`13.27 → 1.89 ms` (`7.02×`, `-3,264` disps)** | `6.74 → 6.32 ms` (`shortconv_residual_f32`) |
| **Multi-Lane RelPos Split-KV (`1..8` lanes)** | `8 ×` per-lane `gqa_split` + `reduce` (`768` disps) | `attn_relpos_bf16_kv_gqa_split_b8` (`96` disps) | `2.14 ms` (`1` lane) | **`12.08 → 3.28 ms` (`3.68×`)** | **`17.66 → 9.91 ms` (`1.78×`)** | `15.55 ms` (`tensor_hd128`) |

   - Across `8×` multi-lane decode (`M = 8`) and `8×` speculative verify (`M = 64`), multi-lane fusion cuts per-step kernel dispatches from **`4,068 → 1,574`** (`-61.3%`) and **`6,281 → 1,977`** (`-68.5%`), reducing GPU step latency from **`40.31 → 29.51 ms` (`1.37×`)** and **`96.55 → 73.92 ms` (`1.31×`)**. `[MEASURED]`
2. **Dual-Pool Zero-Copy Paged RelPos Attention (`page_size = 32`, `Bf16` & `Int8`) & O(1) SWA Reclamation (`48` visits = `8` global + `40` SWA-`1024`)**:
   - Replacing per-session contiguous KV allocations and `140–360 MiB` host-heap KV snapshot copies with two layer-major `KvPagePool`s (`global_kv_pool` over `8` global visits = `1.0 MiB/page`; `local_kv_pool` over `40` SWA-`1024` visits = `5.0 MiB/page`) + `Arc<PhysicalPage>` Radix sharing + compact exact-FP32 `ShortConv` lag sidecars (`< 3.75 MiB`) eliminates all KV copies on checkpoint/restore and bounds live SWA memory per active lane to `sliding_window + spec_capacity = 34` pages (`O(1)` in context length). `[INFERRED]` + `[MEASURED]`
   - **Paged RelPos kernel family (`nn_loop_ops.metal`, `nn_attn_relpos_prefill.metal`, `nn_linear_tensor.metal`)**:
     - `kv_prep_paged_batched_{bf16,int8}`: fused per-lane `ShortConv` / RMSNorm + KV write into `(pool, page_tables[lane * max_pages + logical_page - base_page])` with copy-on-write on shared tail pages.
     - `attn_relpos_paged_{bf16_kv, bf16_kv_gqa_split, bf16_kv_gqa_split_b8, mma_hd128, mma_gqa_bq8_b8_hd128, tensor_hd128}`: indirect page-table gather `(t / 32) - base_page -> phys_slot` preserving exact FP32 relative-position bias `R @ a_{t - q_abs}` and sink-logit online softmax across decode, `8×` verify, `simdgroup_float8x8` portable prefill, and Apple10 `mpp::tensor_ops` prefill.
     - Dual-pool `KvFormat::Int8` (`kv_prep_paged_batched_int8` + `attn_relpos_paged_{int8_kv_gqa_split, int8_kv_gqa_split_b8, tree_int8_kv_gqa_split_b8, mma_int8_hd128, tensor_int8_hd128, tensor_gqa2_int8_hd128, tensor_gqa_int8_hd128}`) stores symmetric per-head `(k_scale, v_scale)` `float2` pairs at page tail offsets (`2 * page_size * H_kv * D_h`) and pre-scales `vv * v_scale` once per key load instead of per accumulator multiply, halving KV DRAM traffic while keeping `100.0%` greedy parity. `[MEASURED]`
   - **Zero-split intra-chunk `ShortConv` staging**: Copying only the `3`-row causal `ShortConv` lag window at `rel_d` inside the forward command buffer (`encode_copy_f32`) records periodic `256`-token Radix checkpoints without splitting wide MoE prefill passes into smaller sub-batches, cutting Peak RSS **`21.53 → 16.02 GiB` (`-5.51 GiB`)** baseline and **`22.36 → 17.56 GiB` (`-4.80 GiB`)** `+dflash2` on `40c` `apple10 / metal4`, while lifting multi-turn Radix reuse (`1× / 8×`) to `80%`: **`10,131.5 / 11,247.5 tok/s`** (`+45.2% / +54.0%`, `8×` wall `5.5 s → 3.6 s`). `[MEASURED]`
3. **Single-Pass 4-Simdgroup Paged RelPos Attention (`attn_relpos_paged_bf16_kv_sg4_hd128`)**:
   - Launching `1` Q-head/TG × `4` simdgroups (`128` threads = `24 × 4 = 96` warps) with `2 KiB` TG SRAM online-softmax reduction strictly when `num_queries <= 8 && max_visible <= 256` eliminates the second `attn_relpos_bf16_kv_reduce` kernel + partial DRAM round-trip, cutting short-context RelPos attention **`1.357 → 0.947 ms` (`-30.2%`)** at `M = 1` and **`1.461 → 0.952 ms` (`-34.8%`)** at `M = 4` verify. `[MEASURED]`

## When Needed (Trigger)
- **Multi-lane batched state & RelPos attention (`1..=8` concurrent lanes)**:
  - Pass per-lane ring slots and sequence lengths in a compact `constant uint4* lane_meta` array (`<= 128 B`, bound in its own `setBytes` slot) to fuse `1..=8` lanes into a single dispatch for `shortconv_batched_f32` (preloading the 3-tap causal lag history into registers and committing the updated ring state on exit), `kv_prep_paged_batched_{bf16,int8}`, and `attn_relpos_paged_{bf16,int8}_kv_gqa_split_b8`.
  - Gate `attn_relpos_paged_bf16_kv_sg4_hd128` strictly to `num_queries <= 8 && max_visible <= 256`.
  - For `2 <= num_queries <= 16 && max_visible > 256` on `apple10 / metal4`, route to direct-DMA `bfloat` `attn_relpos_paged_{tree_,}tensor_gqa_split_hd128` (`-32.4%`, `2.584 → 1.746 ms`; see [`../apple10/metal4_tensor_ops_fp16.md`](../apple10/metal4_tensor_ops_fp16.md)).
  - Switch to `attn_relpos_mma_gqa_bq8_b8_hd128` (`4` SGs sharing `[32, 128]` K/V across `GQA × 8` query rows via `simdgroup_float8x8`) **only** when `max_lane_visible >= 1024` (where KV exceeds L2/SLC residency) or on non-TensorOps families (`apple7`–`apple9`) for short `16 <= M <= 64` prefill.

## Gotchas & Refutations
- **Gotcha — Metal `setBytes` 128-Byte Inline Constant Slot Limit**:
  - Embedding `[uint4; 8]` (`128 B`) per-lane metadata inside a kernel's scalar parameter struct pushes the struct to `160–176 B`, exceeding Genie's `128 B` wide inline constant slot ceiling (`Encoder::set_bytes` panic). Always pass scalar header params in buffer slot `N` and `constant uint4* lane_meta` (`8 × 16 B = 128 B`) in a separate inline slot `N + 1`. `[MEASURED]`
- **Gotcha — Holding Radix `PrefixLease` Locks Across Multi-Turn Generation Blocks O(1) SWA Reclamation**:
  - Once a session clones `Arc<PhysicalPage>` handles into its own page table, holding a `PrefixLease` (`lock_ref > 0`) on the matched Radix leaf prevents `evict_fraction` from reclaiming expired Turn-1 SWA pages during `8×` Turn-2 fan-out (`KV page pool exhausted`). Rely directly on `Arc<PhysicalPage>` reference counting (no long-lived tree lease) so `evict_fraction` can drop unused Radix leaves while active sessions keep their live window pages pinned safely. `[MEASURED]`
- **Gotcha — `Tree::insert` Initializes `last_access = 0` Before Post-Insert `gc(now_ms)`**:
  - Calling `PrefixCache::gc(now_ms)` immediately after `PrefixCache::insert(...)` without touching the newly inserted path stamps `last_access = 0` on the new leaf, causing `gc` to treat it as the coldest leaf (and immediately TTL-evict 100% of new checkpoints once `now_ms > ttl_ms`!). Always touch the inserted `[0..depth)` path at `now_ms` and drop temporary `Restore`/`Vec<PageRef>` handles before invoking `gc(now_ms)`. `[MEASURED]`
- **Refuted — Using `64`-TG `attn_relpos_mma_gqa_bq8_b8_hd128` for Short-Context Multi-Lane Verify (`seq_len < 1024`)**:
  - At `8` lanes × `8` queries (`M = 64`, `seq_len ≈ 280`, total KV across `8` lanes `≈ 9 MB << 48 MB` SLC), `64`-TG `mma_gqa_bq8_b8_hd128` suffers `40 + 24` core wave quantization plus `~40` TG barriers (`15.56 ms`), losing to zero-barrier `attn_relpos_bf16_kv_gqa_split_b8` (`1,024` 1-SG TGs streaming from L2/SLC in **`9.91 ms`**, **`1.57×` faster**). `[MEASURED]`
- **Refuted — Halving `Int8` Split-KV `want_splits` (`192/24` vs `384/48`)**:
  - Cutting `Int8` Split-KV target threadgroups in half (`192` vs `384` at `M = 1`; `384` vs `768` batched) starves 40-core GPUs on `2K–4K` contexts (`3,429 → 2,841 tok/s`). Keep `384/48` and `768/16` split targets across both `Bf16` and `Int8` KV pools. `[MEASURED]`
- **Refuted — `attn_relpos_paged_bf16_kv_sg4_hd128` (`1` Q-head/TG) Above `max_visible = 256` Under `GQA >= 3`**:
  - Extending `attn_relpos_paged_bf16_kv_sg4_hd128` to `max_visible = 1024` forces each Q-head threadgroup to re-read K/V `n_rep = 3×` across `1024` keys, **regressing** `2K`-context attention from **`2.15 → 4.12 ms`** vs GQA-shared Split-KV (`gqa_split + reduce`). Strictly gate `sg4_hd128` to `num_queries <= 8 && max_visible <= 256`. *Re-evaluation trigger*: architectures with `GQA = 1` (MHA) or next-gen GPUs with much larger per-core L2 caches. `[MEASURED]`
- **Refuted — `simdgroup_half8x8` TG-Staged Split-KV GQA Attention (`bq8_split`) at `W = 8, seq ≈ 960`**:
  - Staging `32 × 128` BF16→FP16 K/V in `10.5 KiB` TG SRAM with `3` TG barriers/tile and `1` idle simdgroup (`GQA = 3`) regressed **`2.584 → 2.955 ms` (`+0.371 ms`)** on M5 Max because `3.93 MB/visit << 48 MB` SLC makes zero-barrier SLC reads cheaper than TG-SRAM staging + barriers + BF16→FP16 casts. *Re-evaluation trigger*: single-lane verify contexts (`seq >= 4096`) exceeding SLC capacity, or non-TensorOps families (`apple7`–`apple9`) without direct-DMA `bfloat` `matmul2d`. `[MEASURED]`

## Verification & Provenance
- `cargo test --release -p metal --lib` (`nn::loop_ops::tests` + `nn::relpos_prefill::tests` — `max_abs <= 2.5e-2` vs FP64 CPU reference + negative control), end-to-end zero-copy paged KV + copy-on-write + O(1) SWA reclamation + multi-lane Roofline gating device suites (`34/34 PASS`), and `make verify` (`15/15` suites `PASS` + negative control rejected) on `40c` `apple10 / metal4`.
