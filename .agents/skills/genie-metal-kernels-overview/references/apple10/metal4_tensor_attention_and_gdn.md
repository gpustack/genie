# Metal 4 TensorOps Paged FlashAttention & Chunk-64 WY GDN Prefill/Verify

> Target family: `apple10` (M5 / M5 Max, 40c) · Metal: `metal4` (macOS 26.2+ SDK)
> Status: `✅ Verified`

## Purpose
Accelerate non-GEMM prefill and speculative tree-verify phases on Apple10 (`metal4`) using direct-DMA `INT8 QK^T` + `bfloat V` paged FlashAttention (`attention_prefill_tensor_paged_bf16_impl`), `256`-thread `matmul2d` Chunk-64 WY linear-attention scan (`gdn_wy_{prep,scan}_tensor_c64`), and register-resident `W <= 16` tree-ancestor WY GDN verify (`gdn_step_tree_wy_deferred_w16`).

## Hardware Fact & Roofline
All measurements below come from Apple M5 Max (`40c`, `apple10 / metal4`, `64L`: `48` linear-attention + `16` full-attention `HD = 256`, `H = 5120, I = 17408`) `[MEASURED]`:
- **Paged `BF16` KV Prefill FlashAttention (`attention_prefill_quant_k_paged_bf16` + `attention_prefill_tensor_paged_bf16_impl`)**:
  - Pre-quantizing paged `BF16` keys once per layer into `[kheads, pad32(total_kv), head_dim]` `int8_t` amortizes `quant_k` `96×` across `q_blocks` (`+1.08 ms` across `16` layers).
  - Streaming both `device int8_t` `K` (`127 TFLOPS` `qk_i8`) and `device bfloat` `V` (`pv16`) via hardware `tensor` DMA eliminates manual `k_i8` SMEM copies, while unioning `Bf16AttnStage` at **`10.38 KiB <= 10.66 KiB`** sustains `3` TGs/core = `24` warps/core and cuts `16`-layer `HD = 256` causal paged attention on `3,545` tokens to **`87.23 ms`**.
- **Chunk-64 `matmul2d` WY Linear-Attention Prefill (`gdn_wy_prep_tensor_c64` + `gdn_wy_scan_tensor_c64`)**:
  - Transposing `K^T` (`[128, 64]` `bfloat`) once per `(chunk, key_head)` amortizes `3×` GQA reuse.
  - Parallelizing the `16×16 -> 32×32` inverse merge across all 4 warps, running `gdn_wy_scan_tensor_c64` at `256` threads (`8` warps/TG × `3` TGs/core at `10.0 KiB` unioned `80 B`-strided SRAM = `24` warps/core) so `sg 0..3` (`K @ S^T -> V_new`) and `sg 4..7` (`Q @ S^T -> O`) overlap, and using `matmul2d_descriptor(16, 32, 16)` on diagonal `16×16` causal blocks cuts `48`-layer GDN prefill (`3,545` tokens) to **`34.12 ms` prep + `50.82 ms` scan = `84.94 ms`**.
- **Tree-Parallel `W <= 16` WY GDN Verify (`gdn_bf16_deferred_prep` + `gdn_step_tree_wy_deferred_w16`)**:
  - Replacing sequential 16-node scalar state walks with exact tree-ancestor WY matrix equations on `simdgroup_float8x8` (`160` threads = `1` solver warp + `4` value-slice warps owning `16` named FP32 state regs/lane with `0` `alloca` stack spills) executes `48` GDN tree-verify layers in **`1.52 ms`/step** (`62.52 ms / 41` steps).

## When Needed (Trigger)
- `apple10` + `metal4` paged `BF16` causal FlashAttention prefill (`HD = 256`, long prefill chunks) where `INT8` `QK^T` (`127 TFLOPS`) + direct-DMA `bfloat` `V` outperforms FP16/BF16 `QK^T`.
- `apple10` + `metal4` linear-attention / GDN prefill (`chunk = 64`) and `W <= 16` tree speculative verify (`gdn_step_tree_wy_deferred_w16`).
- **When NOT to use**:
  - Do **NOT** dispatch on `apple7`–`apple9` (no `mpp::tensor_ops`; fall back to `common/chunked_wy_recurrence.md` and `common/splitk_online_softmax.md`).

## Gotchas & Refutations
- **Private-memory stack spill (`alloca`) from dynamic-indexed `thread float` arrays**: Any runtime-indexed local array (`float s[16][4]` in `gdn_step_tree_wy_deferred_w16` or `float4 qkv_reg[16]` indexed by `taps.x - 3` in `gdn_bf16_deferred_prep`) compiles to DRAM-backed stack `alloca` on AGX (**`18.7 -> 1.52 ms`/step** once replaced by fixed named scalars / L1-cached `conv_in` reads). Always audit compiled shaders with `xcrun -sdk macosx metal -std=metal4.0 -O3 -S -emit-llvm`. `[MEASURED]`
- **Threadgroup SRAM union aliasing across sequential phases**: When multiplexing threadgroup buffers (`WyPrepStage` sharing `b00/b10/b11` with `tr_tile`, `Bf16AttnStage` sharing `k_i8`, `sc_exch`, `p_hi`, and `v_half`, or `GdnScanStage` sharing `st_bf16` and `rv_bf16` with `80 B` bank-conflict-free stride), NEVER place live per-chunk arrays (`g_cum`, `beta_s`, `smem_p`) inside raw byte offsets of a flat scratch array without a C++ `union` and explicit read-before-write `threadgroup_barrier`.
- **Refutation — Direct `device bfloat` `Q·K^T` and contiguous `V` repack in `attention_prefill_tensor_paged_bf16_impl`**: Replacing `127 TFLOPS` `INT8` `qk_i8` with `63 TFLOPS` `BF16` `qk_bf16` regressed `3,545`-token `16`-layer attention from `88.8 ms` to `105.7 ms` (`+16.9 ms`), and copying paged `V` (`7.3 MiB`/layer) into a contiguous workspace regressed `+4.9 ms` via SLC eviction. Keep `K` pre-quantized once per layer in `INT8` (`k_i8_pre` streamed via `tensor` DMA) and stream `V` directly from `KvPagePool` via `16`-row `tensor` DMA. `[MEASURED]`
- **Refutation — In-register `float t_col[16]` forward substitution in `gdn_wy_prep_tensor_c64`**: Holding `t_col[16]` in registers alongside live `qk_acc + kk_acc` (`64` VGPRs) crossed an occupancy boundary and regressed `gdn_wy_prep_tensor_c64` from `33.42 ms` to `35.02 ms` (`+1.60 ms`); keep forward substitution in `blk00`/`blk11` threadgroup SRAM (`14.0 KiB <= 16 KiB`, `2` TGs/core). `[MEASURED]`

## Verification & Provenance
- `cargo test -p metal --lib quant_tensor` & `make verify` (`genie-verify kernels` + `--negative-control`), verified on Apple M5 Max (`40c`, `64 GiB`, `macOS 26.6.2`) alongside [`metal4_w4a8_repacked.md`](metal4_w4a8_repacked.md) with `100.0%` greedy parity across `64L` prefill and `16`-node speculative tree verify.
