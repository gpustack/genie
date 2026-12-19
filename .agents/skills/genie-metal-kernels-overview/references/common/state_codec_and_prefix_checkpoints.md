# Block-32 INT8 State Codec & Zero-Split In-Loop Prefix Checkpoints

> Target family: `common` (`apple7`–`apple10+`) · Metal: `metal3 | metal4`
> Status: `✅ Verified` (Metal unit/negative tests and Apple M5 Max end-to-end benchmarks)

## Purpose
Quantize dormant FP32 recurrent states (`48` linear-attention layers × `32 × 128 × 128` = `150 MiB` live FP32 state) on GPU to compact block-32 `INT8` (`38.25 MiB` packed, `3.76×` smaller than FP32) and capture multiple prefill checkpoints inside one GPU pass without splitting `1024`-row prefill chunks.

## Hardware Fact & Roofline
- **State footprint vs KV cache on recurrent-hybrid architectures** `[INFERRED]`:
  - `BF16` dormant packing (`72 MiB` recurrent + `1.5 MiB` conv = `73.5 MiB`) shrinks live `150 MiB` FP32 state by `2×`, whereas block-32 symmetric `INT8` with RNE `BF16` per-block scales (`34 B / 32 elements = 1.0625 B/elem`) stores the same recurrent tensor in `38.25 MiB` (`3.76×` below FP32, `1.88×` below `BF16`), reducing snapshot bandwidth and UMA pressure proportionally.
- **Bitwise `simd_shuffle_xor` reduction (`STATE_CODEC_BLOCK = 32`, `16` values/thread)** `[MEASURED]`:
  - Two adjacent threads in a `32`-thread simdgroup hold `16` contiguous `float` values (`4 × float4`) each and exchange magnitudes via `simd_shuffle_xor(amax, 1u)` with `0 B` threadgroup SRAM and zero barriers.
  - Ordering magnitudes via `as_type<uint>(x) & 0x7fffffffu` orders finite values monotonically while forcing `Inf` (`0x7f800000`) and `NaN` (`> 0x7f800000`) to emit a canonical `NaN` scale (`0x7FC0`) even under Metal fast-math.
- **Zero-split in-loop checkpointing & deferred gap replay (`M = 1..1024`)** `[MEASURED]`:
  - Stopping a `1024`-row prefill pass (`M <= PREFILL_COLD_BLOCK_ROWS`) early for intermediate checkpoints forces an extra full-model weight read (`~15 GiB` HBM per split). Segmenting only the linear-attention recurrence (`conv1d_silu` + `gdn_step` ranges) around `checkpoint_rows` inside a single block pass captures snapshots while keeping full-chunk `1024`-row GEMM throughput (`~4.5–11.5 ms` `read_pack` overhead per chunk on Apple M5 Max).
  - Skipping unused KV `PhysicalPage` handle captures on intermediate checkpoints (capturing KV handles only at `store_depth`) and coalescing `[restore_depth..reuse_depth)` gap replay into the first post-restore `1024`-row prefill chunk removes up to `~80–93%` of redundant page captures and avoids separate short-chunk weight reads.
- **Tail-window checkpoint alignment near `store_depth`**: `[MEASURED]`
  - Under a `1024`-row prefill chunk cap, placing a checkpoint `<= 1024` tokens from `store_depth` (e.g. `3200` on `4128`-token prompts) keeps high-similarity (`~80%`) continuations (`<= 942` tokens) inside **one** prefill chunk rather than spilling into `1024 + 46` tokens (`2` weight passes). On M5 Max (`INT8` KV+act+cached state), shifting an `80%` hit from `3072` (`2` passes) to `3200` (`1` pass) lifted `1× / 8×` prefill throughput from `2,595.6 / 2,754.6 tok/s` (`12.0 s` wall) to `3,170.2 / 3,034.9 tok/s` (`10.9 s` wall), reaching `3,815.2 tok/s` on `845`-row single-chunk runs when cool.
- **In-loop checkpoint + `wy_bf16_out` unification & zero-split coalescing (`40L H=2048 E=256 top-8 I=512 Q4G64`)** `[MEASURED]`:
  - Splitting a short cold prompt (`T <= 2048`) into separate prefix and suffix forwards to capture an intermediate recurrent/KV/memory checkpoint streams all `~22 GB` of model weights across UMA **twice** (`~1.8×` weight-streaming overhead).
  - Unifying `wy_bf16_out` across segmented GDN WY `c64` fast paths (16-byte-aligned BF16 `delta_v` views, `seg_rows >= 64`) and coalescing prefix + tail into one in-loop forward using zero-copy `buffer_view` slicing achieves **`0.0` bit-exact cold-vs-warm parity** (under both `act=auto` and explicit `act=bf16`) when all hardware-boundary invariance rules hold:
    - **Tail alignment**: `tail_align = lcm(page_size, 128)` on Apple10 TensorOps (matching `BM = 128` cooperative `matmul_tensor` tail-split invariance so `1..=32` trailing rows do not fall onto `sg_tensor_sk4`), and `lcm(page_size, 64)` on Apple8 HalfMma.
    - **GDN WY segment floor**: `prefix_rem >= 64 && prefix_rem % 64 == 0` and `tail_rows > 64` for `c64` `wy_bf16_out` invariance.
    - **MoE & sparse-attention cutoffs**: Apple10 `W4A8` MoE coalescing (`M >= 128` tile cutoff, avoiding `W4A16` `COOP`-vs-`SG` drift under explicit `act=bf16`) and single-split QSA boundary (`M >= 153` for Apple10 `_r8` tile-union invariance).
  - Measured Apple M5 Max (`40c`, `64 GiB`, `apple10 / metal4`, `Q4G64`, `GENIE_TRACE_ATTRIBUTION` unset): cold `T <= 2048` requests coalesce to **1** backbone forward (down from `2`), cutting fan-out-1 p50 **`450.9 -> 335.9 ms` (`-25.5%`, `1.34×`)**, prefix-cache (`T = 7,815`) cold latency **`2271.8 -> 1410.0 ms` (`-37.9%`, `1.61×`)**, long-ctx `32k` (`T = 65,536`) cold **`20.29 -> 14.64 s` (`-27.9%`, `1.39×`)**, and Peak RSS **`8.83 -> 6.05 GiB` (`-31.5%`)**. *(Invalidation / re-evaluation trigger: changes to `BM = 128` / `c64` / `M >= 128` / `M >= 153` hardware tile boundaries, or new non-`W4A8` MoE coalescing schedules.)*

## When Needed (Trigger)
- Stateful recurrent-attention / hybrid models (`48` linear-attention layers + paged attention) serving multi-turn workloads with `prefix_cache` enabled, especially at `20%–80%` prefix overlap and `8×` concurrency.
- Keep default dormant state format `exact` (`bf16`) when bit-exact dormant recurrent snapshots are mandated; enable `int8` (`--cached-state-format int8`) alongside `int8` KV/activations to cut snapshot UMA footprint by `1.88×` (`3.76×` vs `fp32`) and unlock finer checkpoint strides (`256` with `128`-token tail refinement).

## Data Orchestration & Minimal MSL Pattern
```metal
// Two adjacent simdgroup threads handle one 32-element block (16 values/thread)
// with 0 B TG SRAM and fast-math-safe NaN/Inf detection via bitwise magnitude.
uint amax = 0u;
for (uint i = 0u; i < 16u; i += 4u) {
    float4 four = *reinterpret_cast<device const float4*>(values + i);
    amax = max(amax, max(max(mag(four.x), mag(four.y)), max(mag(four.z), mag(four.w))));
}
amax = max(amax, simd_shuffle_xor(amax, 1u));
ushort scale_bits = (amax >= 0x7F800000u) ? 0x7FC0u : f32_to_bf16_bits(as_type<float>(amax) * (1.0f / 127.0f));
float scale = bf16_bits_to_f32(scale_bits);
// Pass 2: quantize 4x float4 -> char4 with precise::rint(precise::divide(v, scale)), clamp(-127, 127)
// Thread with (index & 1u) == 0 writes scale_bits at codes + scales_offset + (index >> 1u) * 2
```

## Gotchas & Refutations
- **Un-touched initial radix-tree insertion timestamp causes silent TTL wipeout**: `Tree::insert` pushes leaves with `last_access = 0`; when the runtime supplies real epoch milliseconds (`now_ms >> ttl_ms`), the first `gc(now_ms)` evicts every freshly stored prefix unless `touch(namespace, tokens, now_ms)` stamps the insertion immediately.
- **Hot-budget headroom deadlock in `gc(now_ms)`**: When `live_bytes <= hot_bytes` and `live_bytes + incoming_bytes > hot_bytes`, a plain `gc(now_ms)` that stops at `live_bytes <= hot_bytes` frees `0` bytes and refuses every store forever with `OverBudget`. Always run `gc_with_headroom(now_ms, incoming_bytes)` before inserting `incoming_bytes`.
- **Two `NaN`/clamp traps in symmetric `INT8` codecs**: Metal `fmax(x, nan)` under `-ffast-math` can drop `NaN`; bitwise masking `(as_type<uint>(x) & 0x7fffffffu)` catches `Inf` and `NaN` reliably and maps both to canonical quiet `NaN` scale (`0x7FC0`). Always round with `precise::rint(precise::divide(x, scale))` before clamping `[-127, 127]` and keep `codes_layer_bytes == elements + (elements / 32) * 2` aligned on `16`-byte `elements % 32 == 0` boundaries.
- **CPU `round_ties_even` vs GPU `precise::rint` exactness**: Setting scale using RNE `bf16` on CPU and GPU guarantees exact bit-for-bit parity across CPU validation tests and Metal dispatch on finite, `-0.0`, `Inf`, and `NaN` inputs `[MEASURED]`.
- **Chunk-Shared KV Snapshots, Zero-Copy Streaming Cold Writes & Early Token-0 Emit (128K Prefix Cache)**:
  - Sharing immutable `1024`-token KV chunks (`Arc<KvChunk>`) across continuation snapshots plus tracking `resident_chunk_ids` on recycled warm sessions avoids cloning `O(KV)` buffers on every turn and restores only the delta chunks (`TTFT p50` cut `6.5 s -> 0.53–0.65 s` on 128K multi-turn replay).
  - Serializing cold-tier SSD checkpoints via a zero-copy streaming `PagedByteWriter` directly into `4 MiB` cold pages with a single in-flight background encoder guard (rather than materializing a contiguous `~600–1200 MiB` `Vec<u8>` before writing) cuts Peak RSS by `13–16 GiB` (`46.6 -> 30–32 GiB` / `10.3 GiB` on `Int8` steady state).
  - Emitting token 0 immediately after prefill before committing the trailing drafter/checkpoint persistence and skipping `O(KV)` penalty history replay when penalties are default (`1.0 / 0.0 / 0.0`) removes multi-hundred-ms TTFT stalls. `[MEASURED]`
- **NVMe External N-Gram Table Row Cache Sizing & Wakeup Discipline (128K Contexts)**:
  - On architectures with multi-GiB `F_NOCACHE` external n-gram tables (`16` hash heads/token), a `131,072`-row FIFO cache thrashes completely on `70K–128K` prompts (`1.1M–2.0M` unique rows), stalling every verify round by **`+1.5–5.5 ms`** on synchronous 3-syscall `pread`s while the GPU sits idle. Sizing the lazy host cache to `2,097,152` compact BF16 rows (`512 MiB` ceiling, `0 B` upfront) with 1-bit CLOCK eviction eliminates steady-state decode thrashing (`gap` drops to `< 1 ms`).
  - Never call `Condvar::notify_all()` on a 32-thread `pread` worker pool for 2..8 decode misses at 50–60 Hz (causes an all-core CPU scheduler thundering herd); cap worker count to `~12` and wake strictly `min(misses, workers)` threads via `notify_one()`.
  - **Future `1-sync` architecture for external-table / streamed-expert models**: To eliminate the remaining `Draft <-> Verify` 2-sync GPU sawtooth without placing `10+ GiB` tables in GPU RAM, compute n-gram hashes on GPU directly from drafted tokens, insert an `MTLSharedEvent` mid-graph `HostStep` overlapped with Layer 0 beside-dispatches (`HostStepGpu::Awake` pattern), and store the 2M-row cache in GPU-readable raw quantized Q4G64 bytes (`~198 MiB`) so cache hits write only `u32` slot indices with zero CPU dequant/memcpy. `[MEASURED]`

## Verification & Provenance
- `cargo test --release -p metal --test test_state_codec`: `3 passed; 0 failed` (`i8_b32` bit-exact match vs CPU RNE reference including `-0.0`/`NaN`/`Inf` edges, tolerance `<= 0.65 * (block_max / 127.0) + 1e-6`; `bf16` bit-exact parity; invalid/unaligned shape negative controls rejected).
- `cargo test --release -p cache -p qwen3_5`: `PASS` (CPU/GPU codec round-trip, negative validation, radix `attach_checkpoint` & headroom GC).
- `make lint` (`metallib` 0 warnings) & `make verify`: `PASS`.
- Verified on Apple M5 Max (`40c`, `64 GiB`, `macOS 26.6.2`).
