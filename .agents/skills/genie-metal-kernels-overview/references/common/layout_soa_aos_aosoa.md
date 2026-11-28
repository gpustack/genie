# Memory Layouts: Row-Major SoA vs AoS vs Tile-Interleaved AoSoA

> Target family: `common` (`apple7`–`apple10+`) · Metal: `metal3 | metal4`
> Status: `✅ Verified`

## Purpose
Match on-disk and in-memory weight layouts to GPU coalescing, zero-copy `mmap` RSS budgets, and matrix hardware unpack cost.

## Hardware Fact & Roofline
For a `[N=5120, K=17408]` `Q4G64` projection (272 groups × 32 B = `8,704 B` per row), a 32-lane simdgroup consuming `32` adjacent output rows at group `g = 0` needs `32 × 32 B = 1 KiB`:

| Layout | Cross-Row Layout | Metadata Placement | 32-Lane Stride at `g=0` | Zero-Copy `mmap` | M5 Metal 4 W4A8 Fit |
| --- | --- | --- | --- | --- | --- |
| **Row-Major SoA** (`QxG64`, 64 B aligned) | Row-major `[N, K/8]` | 3 separate arrays (`weight`, `scales`, `biases`) | `8,704 B` between lanes (`270 KiB` span) | **Best** (`3.05 GiB` RSS on 15 GB weights!) | **High** (needs TG SRAM or `SG_M=4` L1 weight-reuse strip walk) |
| **Row-Major AoS** (block-inline super-blocks) | **Still row-major** | Inline per super-block (`144 B` / `210 B`) | `~9.6 KiB` between lanes | Good (CPU-friendly) | **Lower** (non-128B blocks, nested 6-bit sub-scales → heavy ALU; `-36%` prefill on same Apple10 GPU `[MEASURED]`) |
| **Tile-Interleaved AoSoA** (load-time repacked) | `T = 32` rows interleaved per group `g` | `(scale, bias)` packed into 1 `uint32`, `T`-interleaved; 5/6-bit split into Plane-0/Plane-1 | **`32 B` contiguous (`1 KiB` total)** | **Lost** (extra RAM or ~15 GB SSD cache + startup repack time) | **Peak** (1 coalesced load directly into `int8` `ct_b`, zero SRAM, zero barrier) |

## When Needed (Trigger)
- **Keep Row-Major SoA (zero-copy `mmap`)** whenever memory/RSS, instant startup, or zero-copy checkpoint sharing matters, AND whenever workload is `M = 1` decode (already at ~97.8% DRAM BW on M5 Max `[MEASURED]`).
- **Mitigate Row-Major Stride Without Repacking**:
  1. **Staged FP16 (`W4A16`)**: Let all 128 lanes cooperatively load whole rows into threadgroup SRAM, then feed `matmul2d` from SRAM (`58.67 TFLOPS` `[MEASURED]`).
  2. **Zero-Staging Row-Major (`W4A8`)**: Use `SG_M = 4, SG_N = 1` (`128×32`) + strip walk (`WALK = 16`) so 4 simdgroups share the exact same 32 weight columns in L1 cache (`75.33 TFLOPS` `[MEASURED]`).
- **Consider Optional Load-Time AoSoA Cache** ONLY when profiling proves row-major weight fetch / bit-unpacking (e.g. W4A8/W5A8 at large `M`) is the dominant bottleneck AND extra disk/RAM budget is explicitly opted in.

## Gotchas & Refutations
- **Myth refuted**: "GGUF is faster on GPU because of tile interleaving." False — GGUF is still row-major; its inline block structs help CPU locality, not 32-lane GPU matrix coalescing, and its nested 6-bit scales hurt M5 W4A8 (`-36%` prefill vs MLX 4-bit in same engine `[MEASURED]`).
- **CF-6 64-Byte Alignment**: Always align every safetensors tensor offset to 64 bytes (`tools/convert`) so `MTLDevice::newBufferWithBytesNoCopy` maps directly onto file pages without copying (`3.05 GiB` vs `16.7 GiB` RSS `[MEASURED]`).

## Verification & Provenance
- Apple M5 Max Row-Major SoA `Q4G64` vs block-inline AoS (`-36%` prefill on identical GPU due to nested 6-bit sub-scale ALU) `[MEASURED]`.
- Apple M5 Max 64 B aligned zero-copy `mmap` Peak RSS `3.05 GiB` vs host-copied `16.68 GiB` on ~15 GB `Q4G64` weights `[MEASURED]`.
