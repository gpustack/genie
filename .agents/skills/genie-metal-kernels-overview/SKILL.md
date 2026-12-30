---
name: genie-metal-kernels-overview
description: >-
  Genie's living Apple Silicon Metal GPU Hardware Knowledge Base (hw_kb) and
  kernel optimization overview. Organized strictly by kernel mechanism and
  Apple Silicon hardware family (model-agnostic). Use whenever reading,
  writing, debugging, profiling, routing, or optimizing Genie Metal / Metal 4
  kernels (Apple7–Apple10+, M1–M5), choosing bit-width-aware tiling
  (W4/W5/W6/W8/BF16 x A8/A16/A32), sizing parallel verify budgets, or
  back-propagating newly verified hardware findings into the living skill.
---

# Genie Metal Kernels Overview & Hardware Knowledge Base (`genie-metal-kernels-overview`)

> **Core Principle**: High-performance GPU kernels are fundamentally **data orchestration + parallel execution**, grounded in **sensing the real hardware** (compute-to-bandwidth ratio, matrix units, cache/SRAM limits, and bit-width roofline) rather than guessing from another chip or textbook defaults.
>
> **First-Principles Performance Rule (Rule #1 — NO Magic-Constant Tuning)**: Every improvement, enhancement, or speedup MUST solve a physical bottleneck — **UMA memory bandwidth**, **compute/matrix throughput and core occupancy**, **kernel fusion (fewer DRAM round-trips and dispatches)**, **CPU/GPU/NVMe sync elimination**, or **geometry-/hardware-derived sizing**. NEVER iteratively tweak arbitrary ratios, probability thresholds, or budget constants to fit one benchmark boundary; chasing a special ratio sacrifices generality and flexibility. Any cutoff MUST correspond to a real hardware or mathematical boundary (e.g., tile size, TG SRAM occupancy cliff, storage mode, or measured cost-vs-yield curve).
>
> **Model-Agnostic Reference Rule**: Every card under `references/` is organized strictly by **kernel mechanism or hardware family**, never by model brand. Express empirical workloads by tensor shape, precision, and layer geometry (e.g. `1024×17408×5120 Q4G64`, `E=128 top-8 D=2304 I=1152 Q4/Q5/Q8G64`, `64L H=5120 I=17408`).

Modeled after ForgeKernel's `hw_kb`, this repository skill is Genie's **living, GPU-certified hardware knowledge base** for Apple Silicon Metal kernels, partitioned by `(MTLGPUFamily, Metal version)`:

```text
.agents/skills/genie-metal-kernels-overview/
├── SKILL.md                                     # Kernel map, workflow & living-KB rules
└── references/
    ├── TEMPLATE.md                              # Mandatory schema for every kernel/hardware card
    ├── hardware_profiles.md                     # Verified M1–M5 specs, rooflines & M_ridge(W, A)
    ├── common/                                  # Cross-family kernels, dataflow, tiling & scheduling
    │   ├── index.md
    │   ├── kernel_generality_and_blast_radius.md
    │   ├── kernel_evolution_and_revalidation.md
    │   ├── bitwidth_aware_tiling.md
    │   ├── roofline_probe_and_spec_budget.md
    │   ├── layout_soa_aos_aosoa.md
    │   ├── q4_decode_coalescing.md
    │   ├── q5_g64_unpack.md
    │   ├── q568_decode_and_skinny_hmma.md
    │   ├── narrow_bf16_f32_mma_and_stacked_views.md
    │   ├── fwht32_incoherence.md
    │   ├── hq_k4v3_folded_hadamard_kv.md
    │   ├── splitk_online_softmax.md
    │   ├── chunked_wy_recurrence.md
    │   ├── state_codec_and_prefix_checkpoints.md
    │   ├── paged_relpos_attention_and_batched_state.md
    │   ├── segment_bidirectional_attention.md
    │   ├── mla_dsa_and_hyper_connections.md
    │   ├── ggml_quant_and_nvme_io.md
    │   ├── moe_grouped_gemm_and_tiering.md
    │   ├── mxfp4_gdp_wide_residual.md
    │   ├── q3_g64_single_moe.md
    │   ├── radix_select_sampling.md
    │   ├── gpu_residency_keepalive.md
    │   └── ane_heterogeneous_ffn.md
    ├── apple8/                                  # Apple8 (M2 / M2 Ultra) verified hardware recipes
    │   ├── index.md
    │   └── simdgroup_half_mma.md
    └── apple10/                                 # Apple10 (M5 / M5 Max, Metal 4) verified hardware recipes
        ├── index.md
        ├── metal4_tensor_ops_fp16.md
        ├── metal4_w4a8_int8.md
        ├── metal4_w4a8_repacked.md
        ├── metal4_tensor_attention_and_gdn.md
        ├── block_sparse_gqa_and_gpu_topk.md
        ├── relpos_split_kv_attention.md
        ├── small_m_sk4_q6_and_moe_verify.md
        ├── skinny_s8_and_m32_verify.md
        ├── planar_w8a8_r8_sparse_and_bf16_pipeline.md
        ├── w5a8_centered_q5g64.md
        ├── conformer_bidir_attn_and_groupnorm.md
        ├── paged_gqa_sparse_tensor.md
        └── metal4_ggml_matmul2d.md
```

---

## 1. Genie Metal Kernel Architecture Map

All Metal shaders live under `crates/metal/kernels/` and are routed from `crates/metal/src/nn.rs` using two orthogonal gates resolved once at device open:

1. **Primary routing table**: `crates/metal/kernels/machines.table` (`machine <gpu-family> <metal-version>` → selected kernel stems).
2. **Secondary eligibility sidecars**: `<stem>.family` beside every `.metal` file (restricts which `(MTLGPUFamily, Metal)` targets may compile/run that library) and `<stem>.tensor` sidecars routing Apple10+ Metal 4 `mpp::tensor_ops` shaders exclusively into `genie-tensor.metallib` (`-std=metal4.0`).
3. **Hardware-keyed pipeline cache**: `crates/metal/src/cache/schema.rs` (`NamespaceIdentity`: `metallib_digest`, `os_build`, `gpu_name`, `gpu_registry_id`, `gpu_family`).

| Kernel Group | Files in `crates/metal/kernels/` | Role |
| --- | --- | --- |
| **Q4 Decode & Small-Batch** | `nn_linear.metal`, `nn_linear_row.metal`, `nn_mlp_fused.metal` | `M = 1` memory-bound GEMV (`q4_decode_pair`, `fused3`, `gdn4`, `6144_add`), `M = 2..8` skinny HMMA (`S=8` on Apple10, `ks4` on Apple8) |
| **Q4 Half-MMA & Tiled Prefill** | `nn_linear_half.metal` | `simdgroup_matrix` FP16/BF16 prefill (`r64c64t128`, `wide_gemm`, two-pass `q4_dequant_f16_tiled` + `f16_matmul_mma_tiled`) for non-TensorOps families (`apple8`) |
| **Metal 4 TensorOps Prefill & Verify** | `nn_linear_tensor.{metal,tensor}`, `nn_mla_tensor.{metal,tensor}`, `nn_quant_tensor.{metal,tensor}`, `nn_mxfp4_tensor.{metal,tensor}`, `nn_vision_tensor.{metal,tensor}`, `nn_block_sparse_tensor.{metal,tensor}`, `nn_paged_gqa_sparse_tensor.{metal,tensor}`, `nn_hq_kv_tensor.{metal,tensor}` | Apple10 `mpp::tensor_ops::matmul2d` FP16 (`58.7 TFLOPS`, unified `template <uint BITS>` `Q4/Q5/Q6/Q8` small-M `sk{4,8}_{r8,m16,r32,m32}` + `m16_sk8_part` + `gate_up_swiglu_sg_tensor_sk8_m16_to_f16` + `hc_up_gated_mix_q{4,5,6,8}_g64_m16` at `<= 80` VGPRs / `399–554 GB/s`, zero-SRAM `m32`, 5-way fused `q6_matmul_tensor_split5`, mixed `half × bfloat -> float` `bf16_f16a_matmul_tensor{,_m64}`), `4 KiB` `MXFP4` dense & `{64,32,16}` single-matrix MoE (`0x7E00` dynamic extent + cold extreme-`UE8M0` fold), zero-staging row-major W4A8 (`75.3 TFLOPS` dense + 4-bucket `{128,64,32,16}` Grouped MoE `1.541 ms/L`), load-time `512 B` MXU-repacked `Q4G64`/`Q4G32` W4A8 (`104.5 TFLOPS` `M128`, `M16Sk8`/`M32Sk2` verify, cross-TG `m16_sk8_part`, 16-col `q4_gemv_mxu_hw_g64`, multi-row `hc_up_gated_mix_w4a16_mxu_m16`, fused `fwht32`), Absorbed MLA `matmul2d` (`10.6×`), direct-DMA `INT8 QK^T` / `bfloat` Split-KV paged attention, `256`-thread `matmul2d` WY GDN scan, `attn_relpos_{,paged_}tensor_hd128`, `8.50 KiB` `block_sparse_gqa_tensor_hd{128,256}_{bf16,int8}`, `8.50/9.36 KiB` `attn_paged_gqa_sparse_tensor_hd{128,256}_{bf16,int8}`, & `HqK4V3` compressed paged `_r1`/GQA-packed `_m64`/`_m32`/`tree` attention (`nn_hq_kv_tensor.metal`, up to `2.59×` decode @ `64K`, `1.95×` tree verify @ `16K`) |
| **GGML Dense & Quantized MoE** | `nn_ggml_dequant_tables.h`, `nn_ggml_dequant.metal`, `nn_ggml_linear.metal`, `nn_ggml_moe.metal`, `nn_ggml_linear_tensor.{metal,tensor}`, `nn_ggml_moe_tensor.{metal,tensor}` | Universal Metal 3.1 across all **16 dense/embed formats** (`Q8_0`, `Q5_K`, `Q6_K`, `Q4_K`, `IQ4_XS`, `IQ4_NL`, `IQ3_S`, `Q2_0`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_M`, `IQ1_S`, `Q2_K`, `Q3_K`; `240`-cell `GGML_LINEAR_DISPATCH_TABLE`, `16`-cell `GGML_EMBED_DISPATCH_TABLE`, `EmbedWeight::Ggml`, shared `static constant` `nn_ggml_dequant_tables.h` `0 B` TG-SRAM codebooks, all `+64` new dense PSOs at `max_tg = 1024`), `16`-lane/SB `nr0 = 2` `_r1` GEMV (`Q6_K`/`Q4_K`/`IQ4_XS`/`IQ3_S`), `4`-SB/warp `grid.z` grouped `Q5_K`, `_r4` weight-sharing small-block (`Q8_0`/`IQ4_NL`/`Q2_0`), Option 1A coalesced `BM=8, BN=8, BK=256, STRIDE=264` `skinny_r8` (`2 <= M <= 8` on 256-elem super-blocks), **15 fused `ggml_gate_up_swiglu_*_{f32_gemv_r1,f16_skinny_r8}`** (including 2 `sb256_mixed` kernels, `48 B` params, `act_kind ∈ {0, 2, 3}`; `0` new fused PSOs for low-bit heterogeneous FFN pairs), `64×64×32` HMMA (`_m64`), `N`-paneled (`<= 160 MiB`) `dequant_f16_tiled` -> `f16_matmul_mma_tiled`; all **12 grouped MoE formats** (`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `IQ4_NL`, `Q2_0`, `Q1_0` 4th `Block128` `18 B` regime, `MXFP4`) with 4-regime `Block32`/`Block64`/`Block128`/`SuperBlock256` stepping (`K = 640` `down`), `0 B`-SRAM `_r16` indirect GEMV + `5,760 B` `BM=16` `bk32_constlut_m64` + additive 2-matrix `ClampedSquaredRelu` (soft-`tanh`, `act_kind == 6`) & `Silu` (`act_kind == 5`) `up` PSOs (`100%` `down` reuse, `ggml_moe_populate_assign_u32`, `SingleRaw` 2-buffer `MoeSlotPool`); plus Apple10+ Metal 4 `4 KiB` `w_tile` `matmul2d` across all 16 dense (`M >= 9`, `48` PSOs, `0x7E00` NaN-tail `dextents`, zero `160 MiB` scratch) and all 12 MoE formats (`36` PSOs, `BM = 64u` single-pass `up_tensor_m64` across all 12 formats incl. `mxfp4`) |
| **Higher-Bit & Dense Linear** | `nn_linear_q5.metal`, `nn_linear_q6_q8.metal`, `nn_bf16.metal` | `Q5G64` (`10 u32/group`), `Q6G64`, `Q8G64` (`M=1` `_row` + multi-pointer `_row_{pair,triple,quad}`, `M=2..8` `4 KiB` HMMA `_skinny` + `_skinny_{pair,triple,quad}`, `M>=9` `_mma`), and dense `BF16` linear/embedding kernels (`bf16_matmul_mma` `64×64×32` HMMA fallback + `bf16_matmul_tensor` on Apple10) |
| **Online Hadamard (`fwht32`) & Folded-Hadamard KV (`hq_kv`)** | `nn_fwht32.metal`, `nn_hq_kv.metal` | Register-only 5-stage `simd_shuffle_xor` Block-32 Walsh-Hadamard standalone & fused quantizer/SwiGLU/gating bridges (`0 B` SRAM), plus calibration-free `HqK4V3` compressed paged KV (`Full-H_{128,256} + SO(2) 2×2 Haar`, 2D VQ `K4`/`V3` split-plane `4+2`, 1-pass `s_nc`, `4.41×–4.49×` vs `BF16`, universal Metal 3.1 paged write/compact/causal/split/tree readers) |
| **Sparse MoE Grouped GEMV/GEMM** | `nn_moe_grouped.metal`, `nn_mxfp4.metal`, `nn_moe_q3.metal`, `nn_moe_q3_tensor.{metal,tensor}` | Zero-atomic GPU-indirect Grouped MoE GEMV (`M <= 16`, up to `512` experts `16`-SG routers/planners, fused `moe_route_topk_plan_indirect_gemv_e512_f32`), single-wave `only_m16` & `{128, 64, 32, 16}` Bucketed Grouped MoE GEMM (`ClampedSwiGlu` + `moe_combine_shortconv_batched_bf16`) across `Q4/Q5/Q6/Q8/BF16/F32`, universal Metal 3 OCP `MXFP4` (`E2M1` + `UE8M0`) dense & single-matrix MoE (`_r1`/`_r8` GEMV & `{64,32,16}` `ClampedSquaredRelu` HMMA), plus dual-tier affine `Q3G64` (`6 u32` + `BF16` scale/bias) single-matrix MoE (`_r1`/`_r4`/`_r8` GEMV + fused `w2_combine`, `{64,32,16}` HMMA & Apple10 `BK=64` `8 KiB` Metal 4 TensorOps) |
| **Attention, MLA, Indexer, HC & Recurrence** | `nn_attn.metal`, `nn_attn_paged.metal`, `nn_mla.metal`, `nn_dsa_indexer.metal`, `nn_ihc_engram.metal`, `nn_gated_hc.metal`, `nn_gdn.metal`, `nn_gdp.metal`, `nn_wide_residual.metal`, `nn_mrope.metal`, `nn_loop_ops.metal`, `nn_attn_relpos_prefill.metal`, `nn_state_codec.metal` | Paged/decode/prefill/SWA/RelPos/Absorbed MLA (`576`-dim latent KV + tree masks + trailing `precise::pow` YaRN RoPE + simultaneous SWA/compressed-KV + grouped `o_lora`) + `dsa_mqa_paged_hd256_{bf16,int8}` NoPE sparse MQA, two-level & compressed & token-level NoPE sparse top-K indexers (`cand_pin = +1e30f`, `-ffast-math`-safe deterministic prefix-scan radix sort), 4-stream HC/Sinkhorn-20 mHC + `IQ4_NL` (`144 B`) & N-gram table gating, `wide_residual_{read,write,write_read_rmsnorm}_f32` (`float4` `3`-stream fast path), grouped RMSNorm + gated multi-stream HC mix/inject + signed-sqrt broadcast gate + dilated causal Conv1d + compressed block-sparse GQA (`nn_gated_hc.metal`, `8.1 KiB` TG SRAM), FP32 WY-chunked GDN & Rank-`H` Gated DeltaProduct (`nn_gdp.metal`, register-tiled `gdp_step_tree_f32`), multi-axis RoPE/MRoPE, 4-tap `ShortConv`, softcapped gated activations, 3-way batched `R=64` loop controllers, block-32 `INT8`/`BF16` dormant state codec |
| **Speculative Draft & Verify** | `dflash.metal` | Parallel block-diffusion draft attention (8-simdgroup split-K online softmax), block-strided conv/gather, two-range subset top-K, and 8-simdgroup coalesced edge scoring |
| **Encoder-Decoder, Conv2d & Bidirectional Attention** | `nn_conv2d.metal`, `nn_conformer.metal`, `nn_bidir_attn.metal`, `nn_bidir_attn_tensor.{metal,tensor}` | Zero-transpose depthwise-separable Conv2d subsampling (`12.38 KiB` SRAM), bias SwiGLU + `swiglu_bias_to_f16`, Conformer GLU + valid-frame-masked depthwise Conv1d, per-head QK-RMSNorm + NeoX RoPE (`head_dim ∈ 1..=256`), dense dilated Conv1d (`12.25 KiB` SRAM), division-free multi-TG `GroupNorm(1, C)`, GPU `log_softmax_gather_cols_f32`, 1-pass `float4` online-softmax GQA causal decode, & `head_dim ∈ {96, 128, 160}` bidirectional attention (Metal 3 HMMA + Metal 4 10-bit `half`-staged `matmul2d`) |
| **Core, Vision, Sampling & ANE** | `nn_core.metal`, `nn_vision.metal`, `sampling.metal`, `ane_ffn.metal`, `pattern.metal`, `scale.metal` | RMSNorm, activation/quant fusion (incl. `clamped_squared_relu_f32`), ViT ops, GPU sampling, heterogeneous ANE FFN handoff |

---

## 2. Mandatory Workflow Before Writing or Tuning Any Metal Kernel

Follow this hardware-first, blast-radius-safe loop every time:

1. **Classify Ownership Tier First (Generic vs Model-Specific)**
   - Read `references/common/kernel_generality_and_blast_radius.md` before adding or editing any kernel.
   - **Tier 1 (`crates/metal`)**: strictly shape-generic, model-agnostic operator primitives (`gemm`, `gemv`, `moe_grouped`, `flash_attn`, `rmsnorm`, `rope`, `gdn`, `dflash`, `fwht32`). Prefer **additive**, shape-/tier-gated dispatch variants over mutating an already-tuned schedule so optimizing a new model never silently regresses existing models.
   - **Tier 2 (`crates/models/<model>/`)**: keep model-specific glue kernels (architecture-peculiar vision patching/CLS/LayerScale, hardcoded channel fusions, custom depth/loop controllers, checkpoint adapters) isolated inside that model's own crate to contain blast radius. Promote to `crates/metal` only when reused across distinct architectures with a fully parameterized interface.
2. **Sense the Real Hardware First**
   - Query `MTLDevice` for **both** orthogonal axes (`MTLGPUFamily` generation + `Metal` stack version), AND account for the device's **actual compute-to-bandwidth ratio** (not just chip generation; different SKUs within the same family have different core/BW ratios and thermal envelopes).
   - Read `references/hardware_profiles.md`, `references/common/index.md`, and the matching `references/<arch>/index.md` **before** designing a tile, schedule, or batch budget.
3. **Profile Amdahl Breakdown Before Optimizing Any Kernel**
   - Never guess the bottleneck. Measure the end-to-end phase split first (linear GEMMs vs attention vs recurrent linear-attention/SSM vs norm/conv/barriers).
   - Compute the **Roofline ridge point** `M_ridge(W, A)` (`references/common/bitwidth_aware_tiling.md`) to classify the target shape as **memory-bandwidth bound** (`M << M_ridge`), **transition** (`M ~ M_ridge`), or **compute/ALU bound** (`M >> M_ridge`).
4. **Orchestrate Data Before Tuning Compute**
   - Evaluate layout (`Row-Major SoA` vs `AoS` vs `AoSoA` in `references/common/layout_soa_aos_aosoa.md`).
   - Decide **zero-staging register load** vs **threadgroup SRAM staging** using measured occupancy, cache-line coalescing, and barrier cost on the target family.
   - Fuse adjacent memory-bound ops (`gate+up+act`, `down+add`, `norm+quant`, `mul_sigmoid+quant`, `fwht32+quant`) to eliminate DRAM round-trips and GPU barriers.
5. **Verify With Deterministic Probes & Negative Controls**
   - Every new or modified kernel MUST pass:
     1. Zero-warning Metal compilation (`xcrun metal -Wall`).
     2. Numerical parity against an exact FP64/FP32 reference across aligned **and** unaligned tail shapes, plus subnormal/zero/`NaN` edge cases.
     3. A **negative control** (`make verify` + `--negative-control`) confirming perturbed outputs are rejected.
     4. Same-process uncontended microbenchmark (with DVFS warmup) + end-to-end throughput + greedy parity check.
   - Follow `AGENTS.md` naming conventions: name kernels by role/precision/schedule; use GPU-family prefixes/suffixes only when strictly exclusive to one chip family. **Never** use `_m1`–`_m15` (`_m1`, `_m2`, `_m3`, `_m8`, etc.) for row/token counts — always use `_r<rows>` (`_r1`, `_r2`, `_r3`, `_r8`) for row/token counts and reserve `_m<tile>` strictly for matrix tile dimensions `>= 16` (`_m16`, `_m32`, `_m64`, `_m128`).
6. **Mandatory Retrospective & Continuous Knowledge Back-Propagation (Living KB Rule)**
   - **Every time** new Metal hardware or kernel knowledge is produced — a new kernel, tile sweep, Roofline measurement, speculative budget sweep, SDK/compiler gotcha, or **refuted hypothesis** — you **MUST** trace back and record it in this skill as part of the task:
     - Add or update the relevant **kernel- or hardware-named** card under `references/<arch>/<topic>.md` following `references/TEMPLATE.md`, and update `<arch>/index.md` + the Quick Lookup Router below.
     - Keep every card **model-agnostic**: describe workloads by geometry/precision (`M, N, K`, `E, top_k`, `W_bits, A_dtype`) rather than model brands.
     - Tag every numeric claim with explicit provenance: `[MEASURED]` (chip, shape, test/command) or `[INFERRED]` (analytical Roofline bound). Never mix guesses with measurements.
     - Keep committed skill prose free of local timestamps, hostnames, IPs, credentials, and scratch paths (per `AGENTS.md`).
     - Record **negative / refutation findings** prominently under `## Gotchas & Refutations`, always paired with their **invalidation / re-evaluation trigger** (`references/common/kernel_evolution_and_revalidation.md`) so future work neither repeats dead ends on the same hardware nor misses newly unlocked paths on newer chips, OS/SDK versions, or weight layouts.

---

## 3. Quick Lookup Router

| Kernel / Hardware Symptom or Task | Read First |
| --- | --- |
| Deciding shared `crates/metal` vs model-local `crates/models/<model>/` ownership, universal Metal contracts (`16B` alignment, `Encoder` `Drop`, `KernelFamily` attribution) & avoiding cross-model regressions | `references/common/kernel_generality_and_blast_radius.md` |
| Exploring next-gen / previously refuted paths (`W6A8`/`W5A8`/`W8A8`/`FP8`/`FP4`/mixed-precision recurrence) or bringing up a new chip / OS SDK | `references/common/kernel_evolution_and_revalidation.md` |
| Choosing `(BM, BN, BK, SG_M, SG_N)` for `Q4`/`Q5`/`Q6`/`Q8`/`BF16` × `A8`/`A16`/`A32` | `references/common/bitwidth_aware_tiling.md` |
| Self-probing device compute/BW ratio & sizing parallel verify budgets (`apple8` vs `apple10`) | `references/common/roofline_probe_and_spec_budget.md` |
| Deciding zero-copy `mmap` row-major vs load-time tile repacking (AoSoA) | `references/common/layout_soa_aos_aosoa.md` |
| Single-token decode (`M = 1`) or small-batch (`M = 2..32`) under-utilizing DRAM BW | `references/common/q4_decode_coalescing.md` + `references/common/q568_decode_and_skinny_hmma.md` + `references/apple10/skinny_s8_and_m32_verify.md` + `references/apple10/small_m_sk4_q6_and_moe_verify.md` |
| Unpacking `Q5G64` (`10 u32 / 64 weights`, `< 80`-VGPR 3-word window `SK = 8` TensorOps), `Q6G64`/`Q8G64` skinny HMMA, or hitting TG SRAM occupancy cliffs | `references/common/q5_g64_unpack.md` + `references/common/q568_decode_and_skinny_hmma.md` + `references/apple10/small_m_sk4_q6_and_moe_verify.md` |
| Narrow FP32-input BF16 projections (`16×16×32` `simdgroup_float8x8`), low-rank `R=64` loop controllers, stacked `Q6G64` views & depth `AttnRes` mixing | `references/common/narrow_bf16_f32_mma_and_stacked_views.md` |
| Register-only online Block-32 Walsh-Hadamard (`fwht32`) & fused quantizer bridges | `references/common/fwht32_incoherence.md` |
| Calibration-free `HqK4V3` compressed paged KV (`4.41×–4.49×` vs `BF16`): warp-register `Full-H_{128,256} + SO(2) 2×2 Haar`, `128×128 tau=4` 2D VQ, 1-pass `s_nc`, `V3` `4+2` split-plane, Metal 3.1 + Apple10 Metal 4 `_r1`/GQA-packed `_m64`/`_m32`/`tree` + floor `WAVE_TGS=160` Split-KV, & `DC-Box`/`Fwht32`/`2p_ls`/`uint4`-staging refutations | `references/common/hq_k4v3_folded_hadamard_kv.md` |
| Long-context decode / draft attention stalled on 1 simdgroup | `references/common/splitk_online_softmax.md` |
| Sequential linear-attention / delta-rule recurrence dominating prefill | `references/common/chunked_wy_recurrence.md` |
| Compact GPU `INT8`/`BF16` recurrent prefix-state codecs & zero-split multi-checkpoint capture | `references/common/state_codec_and_prefix_checkpoints.md` |
| Dual-pool O(1) SWA + Global zero-copy paged RelPos attention (`Bf16`/`Int8`), single-pass `sg4`, & multi-lane `ShortConv` state fusion | `references/common/paged_relpos_attention_and_batched_state.md` |
| Absorbed MLA (`matmul2d` `10.6×`), `AGXMetalG17X` `32,768 B` TG limit, `-ffast-math` signed-zero radix sort, Apple8 Split-K wide multi-stream reduction (`2.73×`), `hc_inject_scale_add_rmsnorm_f32` `width <= 4096` register-cached `float4` (`2.43×`), Apple8 `M = 2..8` narrow `BF16` routing (`-10.15 ms`), non-`MxuQ4` `batched8` GDN decode (`4.27×`), MXU 4-stream gated HC (`r1` + `m16`), `mHC` drafter tap contract, `bf16_router_shared_gate_f16x_f32`, & batched GDN/QSA verify | `references/common/mla_dsa_and_hyper_connections.md` |
| Role-scoped GGML kernels (**16 dense/embed formats**, **15 fused `ggml_gate_up_swiglu`**, **12 grouped MoE formats** with `+Q1_0` 4th `Block128` `18 B` regime & additive 2-matrix `ClampedSquaredRelu`/`Silu` `up` PSOs, `SingleRaw` 2-buffer `MoeSlotPool`), `nn_ggml_dequant_tables.h` (`0 B` TG-SRAM codebooks), `16`-lane/SB `nr0 = 2` `_r1`, Option 1A `BM=8, BN=8, BK=256` coalesced `skinny_r8` (`-7.90 ms/step`), `BM=16` `5,760 B` `bk32_constlut_m64` (`5` TGs/core, `4.1×`), `0 B`-SRAM `_r16` MoE GEMV, `GDN_TILED_KV_FLAG` (bit-31), `hybrid_kv_attn` 4-SG Split-K (`21.4×`), `% 4 == 2` / `1 B` strides + `ulong` offsets, & `16`-`fd` `F_NOCACHE` `pread` (`149.9k rows/s`) | `references/common/ggml_quant_and_nvme_io.md` |
| Stochastic GPU sampling (`temperature > 0`, `top_k`, `top_p`) slow on large vocabularies (`V >= 150K`) or 8-row verify blocks | `references/common/radix_select_sampling.md` |
| Idle server TTFT spike (`+300–450 ms` after `>= 1.5 s` quiet on M1–M5) | `references/common/gpu_residency_keepalive.md` |
| Heterogeneous GPU:ANE split FFN prefill auto-calibration & idle release/restore | `references/common/ane_heterogeneous_ffn.md` |
| Sparse MoE Indirect Grouped GEMV (`M <= 16`), Layer-First `{128,64,32,16}` Grouped GEMM (`512`-expert `16`-SG scans, `ClampedSwiGlu`, `1024/2112`-row cold prefill), UMA residency & SSD tiering | `references/common/moe_grouped_gemm_and_tiering.md` |
| Native OCP `MXFP4` (`E2M1` + `UE8M0`) single-matrix MoE & Metal 4 `4 KiB` TensorOps (`0x7E00` clamp), Rank-`H` GDP WY/tree recurrence (`st0..st7`), N-stream `wide_residual_write_read_rmsnorm_f32`, GPU `clamped_squared_relu_f32`, NoPE DSA + paged MQA, & Apple8 `M <= 8` verify tile boundary | `references/common/mxfp4_gdp_wide_residual.md` |
| Affine `Q3G64` (`6 u32` + `BF16` scale/bias) 512-expert single-matrix MoE: factored `sum_x` GEMV (`_r1`/`_r4`/`_r8` + `w2_combine`), universal HMMA, & Apple10 `BK=64` `8 KiB` Metal 4 TensorOps | `references/common/q3_g64_single_moe.md` |
| Bidirectional `cu_seqlens` segment attention (`4096×16×72`), register-budget vs L1-streamed `q4` online softmax | `references/common/segment_bidirectional_attention.md` |
| Apple8 (`M2 / M2 Ultra`) half-MMA prefill, two-pass tiled F16 GEMM, skinny decode & AMX co-prefill | `references/apple8/simdgroup_half_mma.md` |
| Apple10 (`M5 / M5 Max`) Metal 4 FP16/BF16 TensorOps (`mpp::tensor_ops`) & zero-SRAM `m32` | `references/apple10/metal4_tensor_ops_fp16.md` |
| Apple10 (`M5 / M5 Max`) Metal 4 zero-staging W4A8 (`int8 × int8 → int32`) prefill, `m64` verify & SDK gotchas | `references/apple10/metal4_w4a8_int8.md` |
| Apple10 (`M5 / M5 Max`) load-time `512 B` MXU-repacked `Q4G64`/`Q4G32` W4A8 (`104.5 TFLOPS`), `W4A16_MXU` (`MxuOnlyQ4`, `m16_sk8_part`, `q4_gemv_mxu_hw_g64`, `hc_up_gated_mix_w4a16_mxu_m16`), `<104`-VGPR RHT `fwht32` & deferred `BF16` residual fusion | `references/apple10/metal4_w4a8_repacked.md` |
| Apple10 (`M5 / M5 Max`) direct-DMA `INT8 QK^T` paged FlashAttention (causal & tree Split-KV), `256`-thread `matmul2d` Chunk-64 WY GDN prefill & tree-parallel `W <= 16` WY GDN verify | `references/apple10/metal4_tensor_attention_and_gdn.md` |
| Apple10 (`M5 / M5 Max`) Split-KV GQA-shared `INT8` paged RelPos tensor attention (single-lane & `b8` batched, causal & tree) | `references/apple10/relpos_split_kv_attention.md` |
| Apple10 (`M5 / M5 Max`) zero-sync 4-pass radix GPU top-K (`block_indexer_topk_i32`) & direct-KV (`Fp32`/`Bf16`/`Int8`) Split-KV SIMD / Metal 4 TensorOps block-sparse GQA | `references/apple10/block_sparse_gqa_and_gpu_topk.md` |
| Apple10 (`M5 / M5 Max`) 64-col planar `Q6`/`Q8` repacking, `W8A8`/`W6A8` prefill + sibling fusion, `_r8` 8-row tile-union block-sparse GQA, `RawBf16Act` inter-op HC pipeline, bounded `HostStepGpuMode::Awake` spin, bulk `weights-cache` packing & demand-paged KV + `MTLResidencySet` | `references/apple10/planar_w8a8_r8_sparse_and_bf16_pipeline.md` |
| Apple10 (`M5 / M5 Max`) centered `q - 16` `Q5G64` `W5A8` & `0.0%`-bloat `PlanarQ5Weight` (`88.84 TFLOPS` `PlanarQ5_BF16` vs `52.58` row-major `W5A8`) | `references/apple10/w5a8_centered_q5g64.md` |
| Apple10 (`M5 / M5 Max`) bidirectional FlashAttention-2 (`head_dim ∈ {96, 128, 160}`, 10-bit `half` vs 7-bit `bfloat`), `bf16_f16a` SwiGLU `down_proj` precision boundary, multi-TG `GroupNorm(1, C)`, 1-pass `float4` GQA causal decode, GPU `log_softmax_gather_cols_f32`, & ANE/4-bit stem refutations | `references/apple10/conformer_bidir_attn_and_groupnorm.md` |
| Apple10 (`M5 / M5 Max`) shape- & `group_size`-general Metal 4 paged GQA/MQA sparse+dense causal attention (`HD ∈ {128, 256}`, `Bf16`/`Int8`, shared & per-KV-head `topk_indices`, ragged `PagedGqaSparseRowDesc`, Split-KV + warp combine) | `references/apple10/paged_gqa_sparse_tensor.md` |
| Apple10 (`M5 / M5 Max`) Metal 4 `matmul2d` (`4 KiB` `w_tile`, `0x7E00` NaN-tail `dextents` DMA, super-block hoisting) for all **16 GGML dense formats** (`48` PSOs, `max_tg = 1024`, `M >= 9`, up to `50.35 TFLOPS` `Q2_0`, zero `160 MiB` scratch) & all **12 grouped MoE formats** (`36` PSOs incl. `Q1_0` + single-pass `BM = 64u` 2-matrix `up_tensor_m64` across all 12 formats incl. `mxfp4`) | `references/apple10/metal4_ggml_matmul2d.md` |
| Adding or updating a GPU-certified kernel/hardware recipe card | `references/TEMPLATE.md` |
