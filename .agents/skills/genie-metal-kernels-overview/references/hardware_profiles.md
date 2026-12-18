# Apple Silicon Hardware Profiles & Rooflines

Reference sheet for sensing Apple Silicon GPU capabilities across `(MTLGPUFamily, Metal version)`.

## 1. Orthogonal Routing Axes

| Axis | Source | Meaning |
| --- | --- | --- |
| **Hardware Generation** | Highest `MTLGPUFamily::AppleN` | Physical microarchitecture & execution units (`apple7`..`apple10+`) |
| **Software / API Stack** | Highest `MTLGPUFamily::MetalN` | Language & runtime capabilities (`metal3` on macOS 13–15, `metal4` on macOS 26+) |

Never assume `metal4` implies Apple10 matrix units: e.g. Apple M2 Ultra on macOS 26 reports `(apple8, metal4)` — it has Metal 4 APIs (`bfloat` MMA) but **no** M5 Neural Accelerators (`nn_linear_tensor` must NOT run on `apple8`).

Similarly, never assume `maxTotalThreadsPerThreadgroup == 1024` holds for register-heavy compute pipelines on `apple8`: kernels with high per-thread live state (e.g. fused TG-SRAM GDN decode, multi-row tree attention, block coreset reduction/sorts) frequently compile to `pipeline.maxTotalThreadsPerThreadgroup() == 384` on `apple8` (vs `>= 512`–`1024` on `apple10`). Keep fixed-size threadgroup reductions/sorts at `<= 256` threads/TG (power of two) or query `device.max_threads_per_threadgroup(kernel)` at runtime. `[MEASURED]`

## 2. Chip Family Profiles

| Family | Chips | Key Microarchitecture | Matrix Unit | ANE Role in LLM Prefill |
| --- | --- | --- | --- | --- |
| `apple7` | M1 / Pro / Max / Ultra | Baseline Apple GPU | `simdgroup_matrix` FP16/FP32 | Pure GPU |
| `apple8` | M2 / Pro / Max / Ultra | Higher SIMD throughput, 32 KiB TG SRAM | `simdgroup_matrix` FP16/FP32 (`bf16` on Metal 4) | Pure GPU |
| `apple9` | M3 / M4 series | Dynamic Caching (unified register/TG SRAM), HW RT | `simdgroup_matrix` FP16/BF16/FP32 | Optional ANE prefill lane (default on) |
| `apple10` | M5 / Pro / Max / Ultra | Per-core **Neural Accelerators** (Metal 4 TensorOps) | `mpp::tensor_ops::matmul2d`: FP16/BF16 **1×**, INT8 **2×** | Pure GPU (optional FFN split only for very long prompts) |

## 3. Verified Reference Hosts (`[MEASURED]` & Spec)

| Host | Family / Stack | GPU Cores | Peak DRAM BW | Read-Only BW `[MEASURED]` | Peak FP16/BF16 TensorOps | Peak INT8 TensorOps | Scalar FP32/INT32 ALU `[INFERRED]` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Apple M2 Ultra (192 GiB)** | `apple8` / `metal4` | `76` | `800 GB/s` | `~680–720 GB/s` | `~27 TFLOPS` (`simdgroup_matrix`) | N/A (no 2× INT8 unit) | `~27 TFLOPS` |
| **Apple M5 Max (64 GiB)** | `apple10` / `metal4` | `40` | `546 GB/s` | `~538 GB/s` | `~61.4–63.7 TFLOPS` | `~122.9–127.4 TFLOPS` | `~7.68 Tera-Inst/s` |

### Key Measured Anchors on Apple M5 Max (`64L H=5120 I=17408`, ~15 GB Row-Major `Q4G64`)
- **Single-token decode theoretical BW ceiling**: `538 GB/s / 15.0 GB ≈ 35.8 tok/s` (actual ~`32.1 tok/s` = **~90–98%** of effective bandwidth after attention/recurrence/norms). `[MEASURED]`
- **FP16 `q4_matmul_tensor` (`1024×17408×5120`, `TK=64`)**: **`58.67 TFLOPS`** (`3.111 ms`, ~92–95% of FP16 TensorOps ceiling). `[MEASURED]`
- **W4A8 `q4_matmul_tensor_w4a8` (`1024×17408×5120`, zero-staging row-major Q4G64)**: **`75.33 TFLOPS`** pure / **`74.11 TFLOPS`** e2e (`2.423 / 2.463 ms`, `1.28×` vs FP16; bounded jointly by ~1.49 ms INT8 TensorOps + ~1.00 ms scalar FP32 per-64-group affine scale+bias fold). `[MEASURED]`
- **Multi-lane verify latency (`64L H=5120 I=17408 Q4G64`)**: `8` rows (`1` lane) ≈ `34.8 ms`, `16` rows (`2` lanes) ≈ `36.8 ms` (`+2 ms`!), `32` rows (`4` lanes) ≈ `44.3 ms`. `[MEASURED]`
- **Thermal note (MacBook Pro M5 Max)**: Sustained 100% TensorOps prefill + concurrent decode induces ~8–10% steady-state thermal clock drop after ~30–40s; always include DVFS warmup AND separate cold vs steady-state readings when comparing kernels. `[MEASURED]`

## 4. Roofline Ridge Point Formula (`M_ridge`)

For a linear layer `Y[M, N] = X[M, K] @ W[N, K]^T` with weight storage `W_bytes` per element (`Q4 = 0.5`, `Q5 = 0.625`, `Q6 = 0.75`, `Q8 = 1.0`, `BF16 = 2.0`):

$$\text{Arithmetic Intensity}(M) \approx \frac{2 M N K}{N K \cdot W_{\text{bytes}}} = \frac{2 M}{W_{\text{bytes}}} \quad \Longrightarrow \quad M_{\text{ridge}} \approx \frac{\text{Peak\_TFLOPS}}{\text{BW\_TB/s}} \cdot \frac{W_{\text{bytes}}}{2}$$

| Host | Precision `(W, A)` | `Peak / BW` | `W_bytes` | `M_ridge` `[INFERRED]` | Practical Kernel Transition |
| --- | --- | ---: | ---: | ---: | --- |
| M2 Ultra (`apple8`) | `W4A16` | `38` | `0.50` | `~10` | `M=1` row/pair → `M=2..3` decode_r2 → `M=4..8` skinny_ks4 → `M≥16` half-MMA |
| M5 Max (`apple10`) | `W4A16` | `116` | `0.50` | `~29` | `M=1` pair/fused → `M=2..8` skinny `S=8` → `9..32` `m32` → `33..64` `m64` → `>64` `128×64` |
| M5 Max (`apple10`) | `W4A8` | `232` | `0.50` | `~58` | Stay FP16/skinny for `M < 32`; engage W4A8 at `M ≥ 32` (`m32`/`m64`/`128×32`) |
| M5 Max (`apple10`) | `W8A16` | `116` | `1.00` | `~58` | Wider `M` needed to amortize 2× weight reads |
| M5 Max (`apple10`) | `W16A16` (BF16) | `116` | `2.00` | `~116` | Bandwidth-bound up to `M ~ 64–128`; prioritize weight reuse |
