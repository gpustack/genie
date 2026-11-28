# <Kernel Mechanism / Hardware Feature Name>

> One file per kernel mechanism, scheduling recipe, or GPU-family hardware trait.
> **Strictly model-agnostic**: describe workloads by tensor geometry `(M, N, K)`,
> sparsity `(E, top_k)`, precision `(W_bits, A_dtype)`, and layer structure — never by model brand.
> Target family: `<common | apple7 | apple8 | apple9 | apple10>` · Metal: `<metal3 | metal4>`
> Status: `🟡 Draft` | `✅ Verified` | `⚠️ Refuted / Superseded`

## Purpose
What kernel bottleneck or hardware dataflow problem this mechanism solves (one sentence).

## Hardware Fact & Roofline
- Hardware unit, peak throughput / bandwidth, SRAM/register limit, and ridge point `M_ridge(W, A)`.
- Distinguish `[MEASURED]` numbers (include chip, tensor shape / geometry, warmup/iters) from `[INFERRED]` analytical bounds.

## When Needed (Trigger)
- Profiler / Amdahl symptom, tensor shape `(M, N, K)`, or bit-width combination `(W_bits, A_dtype)` that calls for this recipe.
- Explicit conditions when **NOT** to use it (e.g. `M < threshold`, chip family mismatch, precision contract).

## Data Orchestration & Minimal MSL Pattern
```metal
// Minimal, self-explanatory Metal Shading Language snippet showing the exact
// memory mapping, lane-to-tile coordinates, cooperative tensor / simdgroup op,
// and synchronization contract. No invented APIs.
```

## Gotchas & Refutations
- Silent failure modes, SDK / compiler version traps (e.g. deployment target macros, template syntax, alignment, tail bounds, NaN/subnormal handling).
- **Refuted alternatives**: approaches tested on real hardware that regressed or stalled (include measured delta AND the **invalidation / re-evaluation trigger** — e.g., scalar ALU ratio, hardware block-scaled `matmul2d`, `group_size`, or layout change — so future generations know when to re-test rather than treating a hardware-era refutation as eternal dogma).

## Verification & Provenance
- Exact test / microbenchmark command and verdict (`PASS`, tolerance, measured `ms` / `TFLOPS` / `GB/s`, negative control status).
- Hardware & OS stack verified on (e.g. `Apple M5 Max (40c, macOS 26.6.2)` / `Apple M2 Ultra (76c, macOS 26)`). Omit local dates, hostnames, and IP addresses.
