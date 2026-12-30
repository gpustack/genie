# Spec: High-Value GSQ-RCO GGUF Alignment, Hybrid Speculation, and UMA Models Guide

Status: Shipped
Type: Feature

## Summary

Extend Genie's native zero-copy GGUF v3 runtime to support four high-value community GSQ-RCO GGUF model families that already share shipped SafeTensors architectures in Genie: `Swift-Qwen4-35B-A3B` / `Qwen4-35B-A3B` (`qwen4exp`), `Hy4.1-Flash` (`hy_v4_flash`), `NemoChonk-Nano-95B-A7B-Preview` (`nemochonk`), and `Muse-Glimmer-1.5-30B` (`muse-glimmer`), including full `mmproj` multimodal vision, `Hy4.1-Flash` bundled `DFly2.1` GGUF speculation, and cross-format hybrid speculation pairing GGUF backbones with SafeTensors `DFlash2` drafters. In parallel, extract verbose per-model execution recipes out of [docs/serve.md](../docs/serve.md) into a new `docs/models.md` guide organized by Apple Silicon Unified Memory (UMA) tier (`16` to `192+` GiB).

## Motivation

Genie already ships verified Metal runtimes and prefix caches for `qwen4`, `hy4_flash`, `mistral_large5`, and `muse_glimmer`. However, GGUF v3 loading in [planner.rs](../crates/genie/src/planner.rs) and [engine.rs](../crates/engine/src/engine.rs) currently routes only `deepseek41` and `qwen4exp` (`IQ4_NL` PLE only). Community GSQ-RCO GGUF releases (non-uniform per-tensor mixed precision in standard GGUF v3) unlock lower Apple Silicon UMA tiers at near-lossless task recovery while avoiding custom offline conversion (figures below from upstream Hugging Face model cards):

| Model Family (Target HF GGUF Repo) | GGUF Arch | Existing Genie Crate | Recommended GSQ-RCO Tier & GPU Size | Upstream / DASLab Quality Retention | UMA Tier Unlock vs Existing MLX `4bit-dynamic` |
| --- | --- | --- | --- | --- | --- |
| `Swift-Qwen4-35B-A3B` (`ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF`) & `Qwen4-35B-A3B` (`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`) | `qwen4exp` | `crates/models/qwen4` | `IQ3_XXS`: `14.47 GiB` Shard 1 (`13.07 GiB` GPU) + SSD `BF16`/`Q8_0` PLE; `IQ3_S`: `15.47 GiB`; `IQ2_S`: `12.47 GiB` | `100.2%` base Qwen4 task avg (`IQ3_XXS`); Swift cuts median thinking tokens by `54.2%` and adds `+7.0 pp` TB 2.1 | Drops GPU footprint from `~20.2 GiB` (`MLX-4bit`) to `~13.1 GiB`, fitting `24 GiB` Macs with room for context |
| `Hy4.1-Flash` (`ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF`) | `hy_v4_flash` | `crates/models/hy4_flash` | `IQ2_S`: `50.39 GiB` (`49.7 GiB` GPU) + SSD `BF16` Engram; `IQ2_XXS`: `41.36 GiB` | AIME25 `99.17`, GPQA-D `93.43`, LCB v6 `83.43`, DeepSWE 1.1 `67.26` vs BF16 `99.58 / 92.76 / 83.05 / 63.72` | Drops backbone from `~78–86 GiB` (`Q4G64`) to `41–50 GiB`, unlocking full-resident `64 GiB` Macs |
| `NemoChonk-Nano-95B-A7B-Preview` (`ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF`) | `nemochonk` | `crates/models/mistral_large5` | `IQ3_XXS`: `34.47 GiB`; `IQ3_S`: `37.22 GiB`; `IQ2_S`: `31.71 GiB` | `99.9%` (`IQ3_S`), `99.8%` (`IQ3_XXS`), `98.7%` (`IQ2_S`) across 5-task avg (TB 2.1 `86.5–87.6`, DeepSWE `68.1–69.9`) | Drops backbone from `53.63 GiB` (`MLX-4bit`, streaming-only on `64 GiB`) to `32–37 GiB` full-resident on `48–64 GiB` Macs |
| `Muse-Glimmer-1.5-30B` (`ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF`) | `muse-glimmer` | `crates/models/muse_glimmer` | `IQ3_XXS`: `11.76 GiB` (`9.26 GiB` GPU); `IQ3_S`: `12.52 GiB`; `IQ2_S`: `11.00 GiB` | `99.7%` (`IQ3_XXS`: AIME25 `98.96`, GPQA-D `90.40`, LCB v6 `91.62`, DeepSWE `69.03`) | Drops backbone from `20.46 GiB` (`MLX-4bit`) to `~9.3–11.8 GiB`, unlocking `24–36 GiB` Macs (and text-only `16 GiB`) |

Codebase inspection of live GGUF v3 headers and Genie's workspace reveals seven concrete gaps:

1. **PLE GGUF dtype lock in `qwen4`**: [ple.rs](../crates/models/qwen4/src/ple.rs) requires `per_layer_token_embd.weight` to be `GgmlType::Iq4Nl`, blocking `Swift-Qwen4-35B-A3B` and `Qwen4-35B-A3B` whose split Shard 2 stores `BF16` (`38.15 GiB`, `256 B/row`) and optional `ngram/*-Q8_0` stores `Q8_0` (`20.27 GiB`, `136 B/row`). Live header census confirms all IQ backbone dense and 40-layer MoE tensor formats in these repos already exist in `crates/metal`, while the host Clock-LRU must size by actual row bytes rather than row count.
2. **Missing GGML Metal kernels for GSQ-RCO IQ tiers**: [ggml_linear.rs](../crates/metal/src/nn/ggml_linear.rs) supports 8 dense formats (`Q8_0`, `Q5_K`, `Q6_K`, `Q4_K`, `IQ4_XS`, `IQ4_NL`, `IQ3_S`, `Q2_0`), and [moe.rs](../crates/metal/src/nn/moe.rs) supports 11 grouped MoE formats (`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `IQ4_NL`, `Q2_0`, `MXFP4`).
   - `Hy4.1-Flash` IQ builds (`IQ2_S`, `IQ2_XXS`) need only **1** new grouped MoE format: `Q1_0` (`ggml_type = 41`, `128` elements / `18 B`, already parsed in [gguf.rs](../crates/models/blocks/src/gguf.rs)).
   - `NemoChonk` IQ builds need 2-matrix `ClampedSquaredRelu` grouped MoE dispatch (with 2-matrix `MoeSlotPool` byte accounting) for existing IQ MoE formats plus dense `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_M`, `IQ1_S`.
   - `Muse-Glimmer` IQ builds need those same dense IQ formats plus dense `Q2_K` and `Q3_K` (8 dense formats total).
3. **Missing GGUF backends, tokenizer profile, and `mmproj` metadata generalization**: `hy4_flash`, `mistral_large5`, and `muse_glimmer` lack GGUF config/weight loaders and `mmproj` adapters. `MmprojHeaderMetadata` in [gguf.rs](../crates/models/blocks/src/gguf.rs) currently mandates `clip.projector_type`, `projector.scale_factor`, and `image_min_pixels`, rejecting `pixtral` and `muse-glimmer-1.5` (`clip.vision.projector_type`). [gguf_tokenizer.rs](../crates/models/blocks/src/gguf_tokenizer.rs) supports `qwen4`, `hy_v4`, and `llama4`, but lacks `tekken-num3` for `nemochonk`.
4. **`DFly2.1` is a new drafter algorithm, not only a GGUF loader**: `Hy4.1-Flash` ships `dfly-Hy4.1-flash-{BF16,Q8_0}.gguf` (`general.architecture = "hy_v4_next_dfly"`, `schema_version = 2`, `mtp_fusion = "fuse012"`, `logit_correction_rank = 128`, `has_confidence_head = true`), extending `hy4_flash`'s existing `hy_v4_flash_dfly` (`schema_version = 1`, slot-0 fusion, `Q4G64`) runtime.
5. **GGUF Hub variant selector bug for `dfly-*.gguf`**: `is_drafter_or_aux_gguf_filename` in [hub.rs](../crates/genie/src/hub.rs) delegates DSpark detection to `blocks::gguf::is_dspark_filename_hint` and token-matches `dflash`, `draft`, `mtp`, and `imatrix`, but omits `dfly`. As a result, `dfly-Hy4.1-flash-{BF16,Q8_0}.gguf` is misclassified as a backbone variant (polluting variant lists and breaking `common_dash_prefix_len`), and `SelectedGgufFiles` / `ResolvedHfModel` cannot selectively download bundled `dfly` drafter files when `--no-speculative` is unset.
6. **No cross-format GGUF backbone + SafeTensors `DFlash2` speculation**: [model.rs](../crates/models/dflash2/src/model.rs) (`MetalVocabularyRef` / `MetalVocabHead` / `EmbedWeight`) lacks `Ggml` weight variants for target `embed_tokens` and `lm_head`, and [qwen4_resident.rs](../crates/engine/src/qwen4_resident.rs) skips `DFlash2` on `is_gguf` checkpoints.
7. **Bloated [docs/serve.md](../docs/serve.md) and missing UMA-tier model guide**: [docs/serve.md](../docs/serve.md) mixes generic HTTP/CLI reference with long per-model command blocks, while users have no single Apple Silicon UMA-tier matrix comparing MLX dynamic and GSQ-RCO GGUF configurations.

### Goals

1. **Zero-new-kernel `qwen4exp` `BF16`/`Q8_0` PLE support**: Enable `ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF` and `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` IQ builds (`IQ3_S`, `IQ3_XXS`, `IQ2_S`) plus existing `qwen3vl_merger` `mmproj` via `genie plan`, `genie model pull`, `genie generate`, `genie serve`, `genie start`, and `genie attach`.
2. **Model-agnostic GGML Metal 3.1 and Metal 4 kernels (`crates/metal`)**:
   - Add `Q1_0` grouped MoE kernels (Metal 3.1 and Apple10+ Metal 4 `matmul2d`) and 2-matrix `ClampedSquaredRelu` GGML grouped MoE dispatch with exact per-expert matrix-count `MoeSlotPool` sizing.
   - Add dense GGML linear (and embed gather) kernels for `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_M`, `IQ1_S`, `Q2_K`, and `Q3_K` across Metal 3.1 and Apple10+ Metal 4 `matmul2d`, verified against FP64 CPU references under `make verify` and `--negative-control` with `0%` regression on shipped models.
3. **GGUF + `mmproj` backends for `hy_v4_flash`, `nemochonk`, and `muse-glimmer` (plus `hub.rs` `dfly` fix)**: Reuse existing `hy4_flash`, `mistral_large5`, and `muse_glimmer` runtimes, prefix caches, Cold Tier codecs, and ViT towers for zero-copy GGUF execution, fix `dfly` classification and optional drafter download in [blocks/src/gguf.rs](../crates/models/blocks/src/gguf.rs) and [hub.rs](../crates/genie/src/hub.rs), and achieve layer hidden-state parity (`cos_sim >= 0.9999`) plus teacher-forced top-1 agreement against `llama.cpp` (allowing divergence only at documented near-tie logit margins) on text and image prompts (and video on `muse-glimmer`).
4. **Hybrid GGUF + SafeTensors `DFlash2` speculation & `Hy4.1` `DFly2.1` GGUF**:
   - Enable `--speculative` / `--speculative-hf` SafeTensors `DFlash2` drafters (`BF16`/`FP8` with online `Q4G64`/`MXU` quantization) on `qwen4exp`, `nemochonk`, and `muse-glimmer` GGUF backbones, proving lossless verification (emitted tokens equal the target verify-path argmax/distribution).
   - Verify `hy_v4_next_dfly` (`schema_version = 2`, `fuse012`, `logit_correction_rank = 128`) math via an upfront spike, then enable `dfly-Hy4.1-flash-{BF16,Q8_0}.gguf` auto-discovery (fail-open) and explicit `--speculative` loading (fail-closed) for `hy_v4_flash` GGUF checkpoints.
5. **Refactor [docs/serve.md](../docs/serve.md) and ship `docs/models.md`**: Extract model-specific execution guides from [docs/serve.md](../docs/serve.md) into `docs/models.md`, organize model recommendations by Apple Silicon UMA tier (`16`, `24`, `32–36`, `48`, `64`, `96–128`, `192+` GiB), validate all commands against clap `--help`, and link `docs/models.md` from [docs/README.md](../docs/README.md) and [docs/serve.md](../docs/serve.md).

### Non-Goals

- Onboarding `ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF` (`qwen35` GGUF); `Muse-Glimmer-1.5-30B` and `Swift-Qwen4-35B-A3B` dominate its capability and UMA tier.
- Supporting MoE K-quant builds (`Q2_K`, `Q3_K`, `Q4_K`, `Q5_K` routed experts in `Hy4.1` `Q2_K_XL`/`Q3_K_S` or `Swift-Qwen4` `Q4_K_S`/`Q3_K_*`); IQ builds deliver higher quality at smaller footprint.
- Adding GGUF `dflash` parsing (`dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf`) to `crates/models/dflash2`.
- Adding GGUF `mtp` speculative loading (`mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` or `qwen4exp` trailing `blk.40` MTP).
- Loading offline MLX-quantized (`Q4G64` with `.scales`/`.biases`) SafeTensors `DFlash2` checkpoints; existing `BF16`/`FP8` SafeTensors `DFlash2` with online quantization stays the sole `DFlash2` input format.
- Adding model-branded CLI flags, new HTTP API endpoints, or linking `libggml` via C/C++ FFI.
- Mutating existing tuned SafeTensors/MLX kernels or dispatch cutoffs in `crates/metal`.

## Proposal

Extend Genie's existing model-agnostic GGUF v3 and GGML Metal foundation rather than duplicating model crates. Each of the four target architectures plugs a GGUF config, weight, and `mmproj` adapter directly into its existing crate (`qwen4`, `hy4_flash`, `mistral_large5`, `muse_glimmer`), sharing all attention, recurrence, MoE streaming, prefix cache, Cold Tier, and serving code. Fix `dfly` classification (`blocks::gguf::is_dfly_filename_hint`) and optional drafter selection in [hub.rs](../crates/genie/src/hub.rs), add one shared `Ggml` target-vocabulary seam in `crates/models/dflash2` so any GGUF backbone can pair with SafeTensors `DFlash2` drafters, validate and add `DFly2.1` GGUF support inside `crates/models/hy4_flash`, and back-propagate verified Metal findings to [genie-metal-kernels-overview](../.agents/skills/genie-metal-kernels-overview/SKILL.md). Finally, separate model runbooks from [docs/serve.md](../docs/serve.md) into a UMA-tier-driven `docs/models.md` playbook.

### User Stories

#### Story 1
As an Apple Silicon developer on a `24`–`64 GiB` Mac, I want `genie plan`, `genie model pull`, `genie serve`, and `genie attach` to load high-value GSQ-RCO GGUF models (`Swift-Qwen4-35B-A3B`, `Hy4.1-Flash`, `NemoChonk-Nano-95B-A7B-Preview`, and `Muse-Glimmer-1.5-30B`) with full multimodal `mmproj` support, so that larger frontier models run fully resident within my Mac's UMA without offline conversion.

#### Story 2
As a local coding-agent user optimizing decode latency, I want to pair GGUF backbones with existing SafeTensors `DFlash2` drafters via `--speculative` / `--speculative-hf` (and auto-load `DFly2.1` GGUF on `Hy4.1-Flash`), so that I get lossless speculative speedup without duplicating drafter formats.

#### Story 3
As a Genie user choosing a model for my Mac, I want [docs/serve.md](../docs/serve.md) to stay concise on server flags and HTTP protocols while `docs/models.md` recommends exact models, quantization formats, speculators, and copy-pasteable `genie serve` / `genie attach` commands grouped by Apple Silicon UMA tier (`16` to `192+` GiB), so that I pick the right configuration in seconds.

### Core Features & Acceptance Criteria

1. **`qwen4exp` Multi-Format GGUF PLE (`BF16` & `Q8_0`) for `Swift-Qwen4-35B-A3B` and `Qwen4-35B-A3B`**
   - Generalize `PleTableBackend` in [ple.rs](../crates/models/qwen4/src/ple.rs) to stream `per_layer_token_embd.weight` from GGUF split/auxiliary shards in `GgmlType::Bf16` (`256 B/row` for `head_dim = 128`, reusing the existing BF16 row upload path) and `GgmlType::Q8_0` (`136 B/row`, dequantized per gathered row batch on host before upload) alongside existing `GgmlType::Iq4Nl`, sizing the host Clock-LRU strictly in bytes (`row_bytes`) with `F_NOCACHE` `pread` and zero UMA mapping of the PLE shard.
   - Verify [hub.rs](../crates/genie/src/hub.rs) handles both flat 2-shard repos (`ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF:IQ3_XXS`, downloading `*-00001-of-00002.gguf`, `*-00002-of-00002.gguf`, and `mmproj-Qwen4-35B-A3B-BF16.gguf`) and missing-shard-2 repos paired with `ngram/` (`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF:IQ3_XXS`), plus explicit `--ple` overrides pointing to `ngram/*-Q8_0.gguf_file` or `ngram/*-Q8_0.gguf`.
   - Pass `genie plan`, `genie generate`, and `genie serve` on `Swift-Qwen4-35B-A3B` (`IQ3_S`, `IQ3_XXS`, `IQ2_S`) with teacher-forced top-1 agreement (`cos_sim >= 0.9999`) against `llama.cpp` on text and image prompts.

2. **Model-Agnostic GGML Metal 3.1 & Metal 4 Kernels (`crates/metal`)**
   - **Grouped MoE additions**:
     - Add `GgmlMoeFormat::Q1_0` (`128` elems / `18 B`, `ggml_type = 41`) across universal Metal 3.1 (`_r16` indirect GEMV + `bk32_constlut_m64`) and Apple10+ Metal 4 `matmul2d` (`4 KiB` `w_tile`).
     - Support 2-matrix `ClampedSquaredRelu` (`up` + `down`, no `gate`) grouped GGML MoE dispatch for `nemochonk` routed experts across existing `IQ1_S`..`IQ3_S` formats, deriving `MoeSlotPool` `RawSplit` slot byte size from actual per-expert matrix count (`2` vs `3`).
   - **Dense linear & embed gather additions**:
     - Extend `GgmlWeightFormat` in [ggml_linear.rs](../crates/metal/src/nn/ggml_linear.rs) with `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_M`, `IQ1_S`, `Q2_K`, and `Q3_K` across Metal 3.1 (`_r1` GEMV, `skinny_r8`, `_m64` HMMA, `dequant_f16_tiled`) and Apple10+ Metal 4 `matmul2d` (`M >= 9`, `4 KiB` `w_tile`, zero `160 MiB` scratch), plus matching embed gather entries.
   - Register every new kernel in [metallib.rs](../crates/metal/src/metallib.rs), [linear_dispatch.rs](../crates/metal/src/nn/linear_dispatch.rs), and [attribution.rs](../crates/metal/src/attribution.rs) (`!= KernelFamily::Other`).
   - Pass `make build metallib` with zero warnings, `MTL_DEBUG_LAYER=1`, `make verify`, and `make verify negative-control` (including `stride % 4 == 2`, `> 4 GiB` offsets, and `0x7E00` NaN tail injection) against FP64 CPU references with zero regression on existing SafeTensors and GGML suites.

3. **GGUF v3 Backends, Tokenizer, `mmproj` Vision, `DFly2.1` GGUF, and `hub.rs` Selection (`hy4_flash`, `mistral_large5`, `muse_glimmer`, `blocks`, `genie`)**
   - **`blocks`**:
     - Add `tekken-num3` BPE pre-tokenizer profile to [gguf_tokenizer.rs](../crates/models/blocks/src/gguf_tokenizer.rs) verified against `llama.cpp` across code, CJK, JSON, and Mistral `[THINK]`/`[TOOL_CALLS]` control tokens.
     - Generalize `MmprojHeaderMetadata` and `inspect_mmproj_gguf` / `discover_compatible_mmproj` in [gguf.rs](../crates/models/blocks/src/gguf.rs) to read `clip.projector_type` with fallback to `clip.vision.projector_type`, make `image_min_pixels` optional (`Option<u32>`), support `spatial_merge_size` when `projector.scale_factor` is absent, and recognize `"hy_v4_flash"`, `"pixtral"`, and `"muse-glimmer-1.5"`, preferring `BF16 > Q8_0`.
     - Add `is_dfly_filename_hint` and `inspect_dfly_gguf` (`general.architecture == "hy_v4_next_dfly"`) to [gguf.rs](../crates/models/blocks/src/gguf.rs) parallel to `is_dspark_filename_hint`.
   - **`genie` Hub variant selector ([hub.rs](../crates/genie/src/hub.rs))**:
     - Delegate `dfly` drafter filtering to `blocks::gguf::is_dfly_filename_hint` inside `is_drafter_or_aux_gguf_filename` so `dfly-Hy4.1-flash-{BF16,Q8_0}.gguf` is never misclassified as a backbone variant and never breaks `common_dash_prefix_len`.
     - Extend `SelectedGgufFiles` and `ResolvedHfModel` with optional `drafter_file` / `drafter_path` so `--model-hf ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF:<variant>` selectively downloads the preferred `dfly-*.gguf` sidecar when `--no-speculative` is unset and downloads `0` drafter bytes when `--no-speculative` is set.
   - **`hy4_flash` (`general.architecture == "hy_v4_flash"`)**:
     - Parse `hy_v4_flash.*` metadata and load zero-copy `MAP_PRIVATE` GGUF backbone (`IQ2_S`, `IQ2_XXS`), external `Hy4.1-flash-Engram-BF16.gguf` (`F_NOCACHE` `pread` + byte-budgeted host Clock-LRU, excluded from GPU UMA), `hy_v4_flash` `mmproj` (`BF16`/`Q8_0`), and `hy_v4_next_dfly` (`dfly-Hy4.1-flash-{BF16,Q8_0}.gguf`, `schema_version = 2`, `mtp_fusion = fuse012`, `logit_correction_rank = 128`, `has_confidence_head = true`, rejecting unknown `schema_version` / `mtp_fusion` values).
     - Achieve `cos_sim >= 0.9999` hidden-state parity and teacher-forced top-1 agreement against `llama.cpp` on text, `> 2048` DSA sparse prompts, image prompts, and `DFly2.1` speculative decode.
   - **`mistral_large5` (`general.architecture == "nemochonk"`)**:
     - Parse `nemochonk.*` metadata (40L hybrid GDP + 8 NoPE Sparse-MQA + DSA + 3-stream wide residual + 512E LatentMoE) and load zero-copy GGUF backbone (`IQ3_S`, `IQ3_XXS`, `IQ2_S`) with `FullResident` promotion and 2-matrix `RawSplit` streaming fallback, plus lazy-loaded `pixtral` `mmproj` (`BF16`/`Q8_0`, `0 B` UMA for text-only traffic).
     - Achieve `cos_sim >= 0.9999` hidden-state parity and teacher-forced top-1 agreement against `llama.cpp` on text, `> 2048` DSA prompts, prefix-cache replay, and image prompts.
   - **`muse_glimmer` (`general.architecture == "muse-glimmer"`)**:
     - Parse `muse-glimmer.*` metadata (52L split SWA-2048 / NoPE, gated attention, `logit_scale`, `final_logit_softcapping = 20.0`) and load zero-copy GGUF backbone (`IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`), plus `muse-glimmer-1.5` `mmproj` (`BF16`/`Q8_0`, supporting `image_url`, `frame_sequence`, and `video_url`).
     - Achieve `cos_sim >= 0.9999` hidden-state parity and teacher-forced top-1 agreement against `llama.cpp` on short, `> 2048` SWA-crossing, multi-turn, and multimodal prompts.
   - **Routing, Planner, CLI & Cold Tier**:
     - Unify local and remote HTTP Range GGUF routing across all 5 supported architectures (`deepseek41`, `qwen4exp`, `hy_v4_flash`, `nemochonk`, `muse-glimmer`) in [engine.rs](../crates/engine/src/engine.rs), [planner.rs](../crates/genie/src/planner.rs) (emitting a drafter-specific error on `--model dfly-*.gguf` and counting `DFlash2` bytes), and [models.rs](../crates/genie/src/models.rs) (`+vision` and drafter badges).
     - Key SSD Cold Tier prefix namespaces on `(backbone quant identity, PLE format/source, mmproj identity)` so format or sidecar switches never collide.

4. **Cross-Format Hybrid Speculation (GGUF Backbone + SafeTensors `DFlash2`)**
   - Add `Ggml` weight support to `MetalVocabHead` and `EmbedWeight` in [crates/models/dflash2/src/model.rs](../crates/models/dflash2/src/model.rs) and [linear_dispatch.rs](../crates/metal/src/nn/linear_dispatch.rs) (`u64` byte offset via `split_u64`, zero duplicate weight copies) so `DFlash2` borrows GGML `lm_head` and `BF16`/GGML `token_embd` directly from any GGUF target model.
   - Enable `--speculative` and `--speculative-hf` SafeTensors `DFlash2` loading on `qwen4exp`, `nemochonk`, and `muse-glimmer` GGUF residents (removing the `is_gguf` skip in [qwen4_resident.rs](../crates/engine/src/qwen4_resident.rs) and wiring equivalent support in `mistral_large5_resident` and `muse_glimmer_resident`).
   - Enforce one unified speculator failure policy across all architectures: explicit `--speculative` / `--speculative-hf` fails closed on incompatibility; auto-discovery fails open with a logged reason.
   - Validate `target_layer_ids < num_hidden_layers` (excluding trailing MTP layers such as `qwen4exp` `blk.40`), preserve `nemochonk` `block_readout` capture semantics and `muse-glimmer` raw `token_embd` (`draftEmbeddingNorm = false`, `draftSoftcap = false`), account `DFlash2` bytes in `genie plan`, and prove emitted tokens equal the target verify-path argmax across all three architectures (`Swift-Qwen4 + RadixArk/Qwen4-35B-A3B-Dflash2`, `NemoChonk + TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`, `Muse-Glimmer + meta-models/Muse-Glimmer-1.5-30B-assistant`).

5. **Documentation Refactor: New `docs/models.md` & Slimmed [docs/serve.md](../docs/serve.md)**
   - Create `docs/models.md` containing:
     1. **Apple Silicon UMA Tier Quick-Pick Matrix** (`16 GiB`, `24 GiB`, `32–36 GiB`, `48 GiB`, `64 GiB`, `96–128 GiB`, `192+` GiB): recommend best models per tier by workload (coding/agentic, fast daily chat, Chinese/knowledge, multimodal/video, decision, ASR), format (`MLX 4bit/5bit/8bit-dynamic` vs `GSQ-RCO GGUF`), expected UMA footprint, recommended `--kv-format` / `--context` / `--concurrency`, and speculator pairing (including GGUF + SafeTensors `DFlash2` examples).
     2. **MLX `4bit-dynamic` vs GSQ-RCO GGUF Decision Guide**: explain clearly when to pick MLX dynamic (higher Metal 4 `W4A8` + ANE prefill compute when full-resident fits) vs GSQ-RCO GGUF (eliminating MoE NVMe streaming or unlocking smaller Macs).
     3. **Per-Model Execution & Attach Runbooks**: copy-pasteable `genie plan`, `genie serve`, and `genie attach` commands plus model-specific caveats (reasoning effort syntax, vision/video limits, PLE/Engram disk notes, anti-overthinking penalties) for every supported Genie model family.
   - Refactor [docs/serve.md](../docs/serve.md) to remove verbose per-model execution sections (`Qwen3.8-Flash-Next`, `DeepSeek-V4.1-Flash`, `Muse-Glimmer-1.5-30B`, `NemoChonk-Nano-95B-A7B-Preview` notes, model-specific bullets under `Flag Relationships & Local Desktop Tuning`, and lengthy model-specific prose under `Speculative Decoding Flags`), retaining concise generic CLI/flag/API documentation with direct links to `docs/models.md`.
   - Update [docs/README.md](../docs/README.md) and `README.md` to link `docs/models.md`.
   - Verify all internal file and heading-anchor Markdown links across `docs/`, `README.md`, `tools/*/README.md`, and `.agents/skills/`, and verify every `genie` CLI command in `docs/models.md` parses against clap.

### Notes / Constraints / Caveats

- **GGUF `mmproj` key discrepancy & live tensor types**: Observed headers show `mmproj-Hy4.1-flash-BF16.gguf` and `mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf` store `clip.projector_type` (`"hy_v4_flash"`, `"pixtral"`), while `mmproj-Muse-Glimmer-1.5-30B-BF16.gguf` stores `clip.vision.projector_type` (`"muse-glimmer-1.5"`). `inspect_mmproj_gguf` must read `clip.projector_type` with fallback to `clip.vision.projector_type`, treat `image_min_pixels` as optional, honor `spatial_merge_size`, allow `F32` on `mm.patch_merger.weight` (`pixtral`), and allow `F16` 2D fallback strictly when `ne[0] % 32 != 0` inside `Q8_0` `mmproj` checkpoints (`Hy4.1-flash-Q8_0` `4304`-wide `v.blk.*.ffn_down.weight`). Also note `mmproj-Hy4.1-flash` `v.position_embd.weight` (`[1152, 16384]`) already strips CLS row `0`, and `mmproj-Muse-Glimmer` splits `pt = 2` Conv3d into `v.patch_embd.weight` and `v.patch_embd.weight.1`.
- **Per-tensor-class GGUF norm centering (verified in T2 PoC)**: All GGUF RMSNorm weights across `hy_v4_flash`, `hy_v4_next_dfly`, `nemochonk`, and `muse-glimmer` are `OneCentered` (`load_shift = 0.0`), but load-time validation must be per-class rather than a blanket `signed_mean > 0.25`: use `SmallPositivePreNorm` (`mean in [0.010, 4.0]`, `pos_frac >= 0.90`) for damped early pre-norms (`hy_v4_flash` `blk.0.ffn_norm` `mean = +0.01845`), `WidePositiveScale` (`mean in [0.25, 25.0]`) for `nemochonk` (`ffn_routed_norm` up to `+12.31`), `SignedHighMagnitude` (`|mean| in [0.50, 10.0]`) for `muse-glimmer` `output_norm.weight` (`signed_mean = -0.0112`, `|mean| = 2.977`), and `UnitScalePositive` (`mean in [0.35, 8.0]`) for standard post/sandwich norms.
- **Per-architecture RoPE layout, `DFly2.1` contract, & pre-baked GGUF transforms (verified in T2 PoC)**:
  - `hy_v4_flash` & `hy_v4_next_dfly`: interleaved `norm_adjacent` MRoPE (`[12, 10, 10]`, modulo-3 selector) with unpermuted Q/K rows, `blk.*.attn_k_b.weight` transposed per head (`[192, 512, 32]`), 0-based `ple.layers = [1, 11, 21, 31]` with pre-folded `engram_gate`, and `DFly2.1` `schema_version = 2` using `sample_from_anchor = true` (`W = n_draft`, proposals from slot `0`), 3-slot `fuse012`, rank-128 logit-space `(W_lm @ Hf) + (W_corr_out @ delta)`, and biased `[3200 -> 1]` `dfly_confidence`.
  - `nemochonk`: text trunk is pure NoPE (`LLAMA_ROPE_TYPE_NONE`) with pre-baked `hc_*` / `ssm_a` transforms, GDP 3-step update ordering `[step=3, head=24, dim]`, and soft-`tanh` `ClampedSquaredRelu` (`(c * tanh(x / c))^2`, `c = 16.0`); `pixtral` `mmproj` uses `NORM` adjacent-pair 2D RoPE (requiring activation permutation or `NORM` dispatch without dirtying `MAP_PRIVATE` weight pages).
  - `muse-glimmer`: both text SWA layers and `muse-glimmer-1.5` ViT `mmproj` (`D = 96`, 1-indexed `(w+1, h+1)`) store `_unpermute_for_rope` `NORM` adjacent-pair Q/K weights, requiring `NORM` RoPE dispatch or activation permutation with `0` dirty `MAP_PRIVATE` pages.
- **2-byte-safe GGML Metal contract & format quirks**: Enforce `device const uchar*` + 64-bit `ulong` byte offsets (`split_u64`), `<= 128 B` `#[repr(C)]` parameter structs, `static constant` IQ codebooks (`0 B` TG SRAM), `maxTotalThreadsPerThreadgroup >= 256`, and `0x7E00` NaN-tail immunity on Apple10 Metal 4 `4 KiB` `w_tile` kernels. Explicitly handle odd-block-count `stride % 4 == 2` (`IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_S`, `Q3_K`, `Q1_0`), `IQ1_M` reconstructed scale (no leading `f16 d`), `Q3_K` `d` at offset `108`, and `Q2_K` `d`/`dmin` at offsets `80`/`82`.
- **Metal 4 vs MLX Roofline trade-off**: On Apple10+, MLX `W4A8` MXU repacking (plus Apple9+ ANE FFN co-prefill on dense `Q4G64`) provides higher prefill compute throughput than GGML codebook-dequantized `matmul2d`. `docs/models.md` must document this architectural trade-off clearly without embedding machine-local benchmark numbers.
- **No magic constants**: All UMA auto-sizing, dispatch cutoffs, and `DFlash2` verify lane limits must derive from physical hardware tile/memory geometry.

### Boundaries

- **Always:** Keep `crates/metal` and `crates/models/blocks` operator primitives strictly model-agnostic (zero model brand names in Metal files/kernels/dispatch tables; GGUF header metadata inspectors in `crates/models/blocks/src/gguf.rs`, such as `inspect_mmproj_gguf`, `inspect_dspark_gguf`, and `inspect_dfly_gguf`, are the sole metadata-parsing exception). Follow `_r<rows>` / `_m<tile >= 16>` kernel naming grammar. Enforce `#![forbid(unsafe_code)]` outside vetted Metal/FFI modules. Run `make build metallib`, `make lint`, `make test`, `make verify`, and `make verify negative-control` before merging. Back-propagate new verified Metal findings into [genie-metal-kernels-overview](../.agents/skills/genie-metal-kernels-overview/SKILL.md).
- **Ask first:** Changing shared workspace dependencies, adding new external Rust crates, altering `crates/engine`'s public API signatures, or expanding scope to `Qwen3.8-27B` GGUF / MoE K-quant kernels / GGUF `dflash` or `mtp` loaders.
- **Never:** Mutate tuned SafeTensors/MLX kernels or dispatch cutoffs in place, link `libggml` via FFI, map `38–118 GiB` PLE/Engram tables resident into GPU UMA, or commit local host paths, credentials, timestamps, or local benchmark reports into repository files.

### Risks and Mitigations

- **High blast radius from adding 8 dense GGML formats + 1 MoE format across Metal 3.1 and Metal 4** → Keep every new format behind additive enum variants and separate dispatch rows; reuse existing MoE IQ dequant helpers cleanly; verify both new and canonical existing shapes under `make verify` and `--negative-control` (including `0x7E00` NaN tail injection) before touching model crates.
- **`Hy4.1` `DFly2.1` (`hy_v4_next_dfly`, `schema_version = 2`, `mtp_fusion = fuse012`, `logit_correction_rank = 128`) is a new drafter algorithm rather than a loader-only change** → Run upfront PoC `T2` (`Gate: review`) to pin exact math and tensor layout against `llama.cpp` before `T6`; fail closed on unknown `schema_version` / `mtp_fusion` when explicit `--speculative` is passed, and fail open to baseline decode on auto-discovery.
- **Silent numerical corruption from GGUF norm centering or RoPE Q/K row-order mismatches** → Add load-time per-class norm mean assertions and first-layer FP64 RoPE permutation probes (`T2`, `T6`, `T7`, `T8`) with deliberate negative controls.
- **Acceptance-length drop or invalid layer capture when pairing SafeTensors `DFlash2` with GGUF backbones** → Validate `target_layer_ids` against non-MTP hidden layers, preserve `nemochonk` `block_readout` and `muse-glimmer` raw `token_embd` contracts, rely on `Baseline -> Probe -> Decide` to disable low-yield speculation automatically, and document `IQ3_XXS`/`IQ3_S` as the recommended `DFlash2` pairings in `docs/models.md`.
- **Disk exhaustion on local `64 GiB` Apple10 dev host when pulling multiple GGUF + PLE/Engram checkpoints alongside Rust build artifacts** → Run pre-flight disk hygiene (`df -h /`, `genie model rm` for unneeded local `4bit-dynamic` checkpoints, and targeted `cargo clean`) before e2e checkpoint downloads.
- **`docs/serve.md` link rot after extracting model sections to `docs/models.md`** → Audit all file and anchor cross-references across `README.md`, `docs/*.md`, `tools/*/README.md`, and `.agents/skills/` and validate `docs/models.md` commands against clap in `T12`.

## Design Details

### Commands

**Build & test environment**: Local Apple Silicon Apple10+ host (`64 GiB` UMA, macOS `26.x` / Metal 4). Before downloading large GGUF + PLE/Engram test fixtures (e.g., `Hy4.1-flash` Engram `118 GiB`, `Swift-Qwen4` BF16 PLE `38 GiB`), reclaim disk space by removing unneeded local `4bit-dynamic` caches and pruning Rust build artifacts:

```sh
# Pre-flight disk hygiene before e2e checkpoint pulls
df -h /
genie model ls
# Remove unneeded local 4bit-dynamic models to free space, e.g.:
# genie model rm <owner/repo> -y
# Prune stale Rust build cache when disk gets tight:
# cargo clean

# Rebuild embedded Metal libraries after any .metal/.family/.tensor edit
make build metallib

# Format, clippy, metallib freshness, and spec validation
python3 hack/lib/verify-specs.py
make lint

# Workspace unit/integration tests and shipped Metal kernel verification
make test
MTL_DEBUG_LAYER=1 make verify
make verify negative-control

# Targeted crate verification during task execution
cargo test -p blocks --test gguf_loader
cargo test -p metal --test ggml_spike
cargo test -p dflash2
cargo test -p qwen4
cargo test -p hy4_flash
cargo test -p mistral_large5
cargo test -p muse_glimmer
cargo test -p engine
cargo test -p genie
```

### Project Structure

```text
crates/
  metal/
    kernels/
      nn_ggml_dequant.metal        # Shared GGML block dequant helpers (+ Q1_0, Q2_K, Q3_K)
      nn_ggml_linear.metal         # Metal 3.1 dense GGML linear & embed (+ 8 low-bit formats)
      nn_ggml_linear_tensor.metal  # Apple10 Metal 4 matmul2d dense GGML (+ 8 low-bit formats)
      nn_ggml_moe.metal            # Metal 3.1 grouped GGML MoE (+ Q1_0, 2-matrix ClampedSquaredRelu)
      nn_ggml_moe_tensor.metal     # Apple10 Metal 4 grouped GGML MoE (+ Q1_0, 2-matrix ClampedSquaredRelu)
    src/nn/{ggml_linear,moe,moe_pool,linear_dispatch}.rs
    src/{metallib,attribution}.rs
  models/
    blocks/src/{gguf,gguf_tokenizer}.rs  # mmproj dual-key + hy_v4_next_dfly inspection, tekken-num3 pre-tokenizer
    dflash2/src/model.rs                 # MetalVocabularyRef / MetalVocabHead Ggml variants (u64 offset)
    qwen4/src/{ple,weights,model}.rs     # BF16/Q8_0 GGUF PLE streaming + Ggml vocab export
    hy4_flash/src/{config,weights,engram,vision,dfly2,model}.rs  # GGUF + mmproj + DFly2.1 GGUF
    mistral_large5/src/{config,weights,vision,model}.rs          # nemochonk GGUF + pixtral mmproj + Ggml vocab
    muse_glimmer/src/{config,weights,vision,model}.rs            # muse-glimmer GGUF + mmproj + Ggml vocab
  engine/src/{engine,qwen4_resident,hy4_flash_resident,mistral_large5_resident,muse_glimmer_resident}.rs
  genie/src/{hub,planner,models,main}.rs
tools/verify/src/kernels.rs              # FP64 CPU reference parity + negative controls for new GGML kernels
docs/
  README.md                              # Register docs/models.md
  serve.md                               # Slimmed generic CLI, flags, and HTTP API guide
  models.md                              # New Apple Silicon UMA-tier model selection & execution playbook
```

### Code Style

Follow Genie's naming and safety standards (`#![forbid(unsafe_code)]`, `UpperCamelCase` acronyms like `Ggml`, `Bf16`, `Q8_0`, model-agnostic operator names in `crates/metal`, and compiler-derived `#[repr(C)]` Metal parameter structs using `split_u64` for 64-bit byte offsets). Additive enum extension in [crates/models/dflash2/src/model.rs](../crates/models/dflash2/src/model.rs) (paired with `EmbedWeight::Ggml` in [linear_dispatch.rs](../crates/metal/src/nn/linear_dispatch.rs)):

```rust
/// Borrowed `lm_head` weight descriptor for [`MetalVocabularyRef`].
#[derive(Clone, Copy)]
pub enum MetalVocabHead<'a> {
    Linear(metal::nn::LinearWeight<'a>),
    MxuQ4(&'a metal::nn::MxuQ4Weight),
    Ggml {
        format: metal::nn::GgmlWeightFormat,
        weight: &'a Buffer,
        weight_offset_bytes: u64,
    },
}
```

### Implementation Plan

Tasks are ordered as vertical tracer bullets with disjoint `Owns:` globs so independent waves execute in parallel (`my-build <title> team`).

#### Wave 1 — Shared Foundations & De-Risking PoCs

- [x] **T1 · `blocks` GGUF `mmproj`, `dfly`, `tekken-num3`, & geometry invariants**
      Blocked by: None
      Owns: `crates/models/blocks/src/gguf.rs`, `crates/models/blocks/src/gguf_tokenizer.rs`, `crates/models/blocks/tests/**`
      Gate: review
      Acceptance: `inspect_mmproj_gguf` and `discover_compatible_mmproj` read `clip.projector_type` with fallback to `clip.vision.projector_type`, treat `image_min_pixels` as optional (`Option<u32>`), honor `spatial_merge_size`, and accept `"hy_v4_flash"`, `"pixtral"`, and `"muse-glimmer-1.5"` (`BF16 > Q8_0`, rejecting mismatched projectors); `is_dfly_filename_hint` and `inspect_dfly_gguf` validate `general.architecture == "hy_v4_next_dfly"`; `tekken-num3` pre-tokenizer matches pinned `llama.cpp` tokenization on code, CJK, JSON, and Mistral `[THINK]`/`[TOOL_CALLS]` control tokens (rejecting unknown profiles); `GgmlType::Q1_0` (`41`) round-trips cleanly and unknown `ggml_type` IDs return typed errors.
      Verify: `cargo test -p blocks`

- [x] **T2 · `DFly2.1` (`hy_v4_next_dfly`) & GGUF RoPE / Norm Contract PoC**
      Blocked by: None
      Owns: `crates/models/hy4_flash/tests/dfly2_1_contract.rs`
      Gate: review
      Acceptance: Synthetic contract tests and reference math verification pin `hy_v4_next_dfly` (`schema_version = 2`, `mtp_fusion = fuse012`, `logit_correction_rank = 128`, `has_confidence_head = true`) tensor layout and equations against `llama.cpp`, assert rejection of unknown `schema_version` / `mtp_fusion`, and record verified GGUF per-class norm centering and RoPE Q/K row-order expectations for `hy_v4_flash`, `nemochonk`, and `muse-glimmer` (with deliberate wrong-RoPE and zero-centered-norm negative controls that fail).
      Verify: `cargo test -p hy4_flash --test dfly2_1_contract`

- [x] **T3 · `qwen4exp` `BF16` & `Q8_0` GGUF PLE Streaming (`Swift-Qwen4` & `Qwen4-35B`)**
      Blocked by: None
      Owns: `crates/models/qwen4/src/ple.rs`, `crates/models/qwen4/src/weights.rs`, `crates/models/qwen4/src/model.rs`, `crates/models/qwen4/tests/gguf_ple_formats.rs`
      Acceptance: `PleTableBackend` streams `per_layer_token_embd.weight` in `BF16` (`256 B/row`) and `Q8_0` (`136 B/row`, host-dequantized per gathered batch) alongside `IQ4_NL` using byte-budgeted Clock-LRU and `F_NOCACHE` `pread` with zero UMA mapping of the PLE shard; truncated shards or wrong `head_dim` return `InvalidShape`; `qwen4` exports GGML `embed_tokens`/`lm_head` descriptors for `TargetVocabulary` and keys Cold Tier namespace by PLE format; synthetic + live `Swift-Qwen4-35B-A3B` (`IQ3_XXS`) parity passes.
      Verify: `cargo test -p qwen4`

#### Wave 2 — Grouped MoE Metal Primitives

- [x] **T4 · `Q1_0` Grouped MoE & 2-Matrix `ClampedSquaredRelu` GGML MoE Kernels (Metal 3.1 + Metal 4)**
      Blocked by: T1
      Owns: `crates/metal/kernels/nn_ggml_moe*`, `crates/metal/src/nn/moe.rs`, `crates/metal/src/nn/moe_pool.rs`, `crates/metal/tests/ggml_moe_q1_and_2mat.rs`
      Gate: review
      Acceptance: `GgmlMoeFormat::Q1_0` (`128` elems / `18 B`) and 2-matrix `ClampedSquaredRelu` (`up` + `down`, no `gate`) grouped MoE kernels compile cleanly across Metal 3.1 (`_r16` indirect GEMV + `bk32_constlut_m64`) and Apple10 Metal 4 `matmul2d` (`4 KiB` `w_tile`, `0x7E00` NaN-tail safe); `MoeSlotPool` `RawSplit` slot sizing derives from actual per-expert matrix count (`2` vs `3`); block geometry matches `blocks::gguf::GgmlType`; `stride % 4 == 2` and `> 4 GiB` offsets pass against FP64 CPU reference under `MTL_DEBUG_LAYER=1`.
      Verify: `make build metallib && MTL_DEBUG_LAYER=1 cargo test -p metal --test ggml_moe_q1_and_2mat`

#### Wave 3 — Dense GGML Metal Primitives & `Hy4.1-Flash` GGUF (Parallel)

- [x] **T5 · 8 Low-Bit Dense GGML Linear & Embed Kernels (Metal 3.1 + Metal 4) + `tools/verify` Suites**
      Blocked by: T4
      Owns: `crates/metal/kernels/nn_ggml_dequant*`, `crates/metal/kernels/nn_ggml_linear*`, `crates/metal/src/nn/ggml_linear.rs`, `crates/metal/src/nn/linear_dispatch.rs`, `crates/metal/src/metallib.rs`, `crates/metal/src/attribution.rs`, `tools/verify/src/**`
      Gate: review
      Acceptance: `GgmlWeightFormat` (`ALL` expanded to 16) and `EmbedWeight::Ggml` support `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_M`, `IQ1_S`, `Q2_K`, and `Q3_K` across Metal 3.1 (`_r1`, `skinny_r8`, `_m64`, `dequant_f16_tiled`) and Apple10 Metal 4 `matmul2d` (`M >= 9`, `4 KiB` `w_tile`, `0x7E00` NaN-tail safe) with `IQ1_M` reconstructed scale, `Q3_K` `d@108`, and `Q2_K` `d@80`/`dmin@82` verified; every kernel is registered in `metallib.rs` and `attribution.rs` (`!= Other`); geometry consistency test verifies `GgmlType`, `GgmlWeightFormat`, and `GgmlMoeFormat` agree; `make build metallib`, `MTL_DEBUG_LAYER=1 make verify`, and `make verify negative-control` pass with zero warnings and zero regressions.
      Verify: `make build metallib && MTL_DEBUG_LAYER=1 make verify && make verify negative-control`

- [x] **T6 · `Hy4.1-Flash` GGUF Backbone, NVMe `BF16` Engram, `mmproj`, & `DFly2.1` GGUF**
      Blocked by: T1, T2, T4
      Owns: `crates/models/hy4_flash/src/**`, `crates/models/hy4_flash/tests/gguf_parity.rs`
      Gate: review
      Acceptance: `hy4_flash` parses `hy_v4_flash.*` GGUF metadata, loads zero-copy `IQ2_S`/`IQ2_XXS` backbones (with load-time norm mean check and RoPE probe), streams `Hy4.1-flash-Engram-BF16.gguf` via `F_NOCACHE` `pread` + byte-budgeted Clock-LRU outside GPU UMA, loads `hy_v4_flash` `mmproj` (`BF16`/`Q8_0`), and executes `hy_v4_next_dfly` (`dfly-Hy4.1-flash-{BF16,Q8_0}.gguf`, `schema_version = 2`, `fuse012`, `logit_correction_rank = 128`, rejecting unknown schema/fusion); synthetic and live parity passes (`cos_sim >= 0.9999`, teacher-forced top-1 agreement on text, `> 2048` DSA, image, and `DFly2.1`).
      Verify: `cargo test -p hy4_flash`

#### Wave 4 — Dense-GGML Model Backends & Hybrid `DFlash2` Seam (Parallel)

- [x] **T7 · `NemoChonk-Nano-95B` (`nemochonk`) GGUF Backbone & Lazy `pixtral` `mmproj`**
      Blocked by: T1, T2, T5
      Owns: `crates/models/mistral_large5/**`
      Gate: review
      Acceptance: `mistral_large5` parses `nemochonk.*` GGUF metadata, loads zero-copy `IQ3_S`/`IQ3_XXS`/`IQ2_S` backbones (`FullResident` + 2-matrix `RawSplit` streaming, load-time norm mean check, RoPE probe), wires `tekken-num3` GGUF tokenizer, lazy-loads `pixtral` `mmproj` (`BF16`/`Q8_0`, `0 B` UMA for text-only runs), and exports `block_readout` capture + GGML vocabulary descriptors; synthetic and live parity passes (`cos_sim >= 0.9999`, teacher-forced top-1 agreement on text, `> 2048` DSA, prefix replay, and image).
      Verify: `cargo test -p mistral_large5`

- [x] **T8 · `Muse-Glimmer-1.5-30B` (`muse-glimmer`) GGUF Backbone & `mmproj` Vision/Video**
      Blocked by: T1, T2, T5
      Owns: `crates/models/muse_glimmer/**`
      Acceptance: `muse_glimmer` parses `muse-glimmer.*` GGUF metadata (52L split SWA-2048/NoPE, gated attention, `logit_scale`, `final_logit_softcapping = 20.0`), loads zero-copy `IQ3_S`/`IQ3_XXS`/`IQ2_S`/`IQ2_XS` backbones (with load-time norm mean check and RoPE probe), loads `muse-glimmer-1.5` `mmproj` (`BF16`/`Q8_0`, supporting `image_url`, `frame_sequence`, and `video_url`), and exports GGML vocabulary descriptors preserving raw `token_embd` (`draftEmbeddingNorm = false`, `draftSoftcap = false`); synthetic and live parity passes (`cos_sim >= 0.9999`, teacher-forced top-1 agreement across short, `> 2048` SWA, multi-turn, and multimodal prompts).
      Verify: `cargo test -p muse_glimmer`

- [x] **T9 · `dflash2` Cross-Format `TargetVocabulary` `Ggml` Seam**
      Blocked by: T5
      Owns: `crates/models/dflash2/**`
      Gate: review
      Acceptance: `MetalVocabHead::Ggml` (`u64` offset via `split_u64`) and `EmbedWeight::Ggml` borrow target GGML `lm_head` and `token_embd` with zero duplicate weight allocation; `DFlash2` validates `target_layer_ids` strictly below non-MTP `num_hidden_layers` and checks `hidden_size` / `vocab_size` fail-closed; synthetic GGML-target + BF16-drafter test proves verify-path lossless token equivalence and rejects off-by-one `vocab_size` or MTP layer index.
      Verify: `cargo test -p dflash2`

#### Wave 5 — Engine Residents, Hub `dfly` Fix, & Planner Integration (Parallel)

- [x] **T10 · Engine Residents, Hybrid Speculation Wiring, & Cold Tier Namespace Alignment**
      Blocked by: T3, T6, T7, T8, T9
      Owns: `crates/engine/**`
      Gate: review
      Acceptance: `engine.rs` routes `hy_v4_flash`, `nemochonk`, and `muse-glimmer` GGUF paths; `qwen4_resident`, `mistral_large5_resident`, and `muse_glimmer_resident` enable SafeTensors `DFlash2` on GGUF targets (explicit `--speculative` fails closed, auto-discovery fails open with logged reason); `hy4_flash_resident` wires `DFly2.1` GGUF auto-discovery/explicit loading; Cold Tier prefix namespaces incorporate `(backbone quant identity, PLE format, mmproj identity)` so format switches miss cleanly while identical runs hit.
      Verify: `cargo test -p engine`

- [x] **T11 · CLI Hub `dfly` Fix, Local/Remote Planner Routing, & `genie model` Badges**
      Blocked by: T1, T3, T6, T7, T8, T9
      Owns: `crates/genie/**`
      Acceptance: `hub.rs` filters `dfly` via `blocks::gguf::is_dfly_filename_hint` (fixing `common_dash_prefix_len` and candidate lists on `Hy4.1-flash-GSQ-RCO-GGUF`), adds optional `drafter_file`/`drafter_path` skipped under `--no-speculative`, and handles `Swift` 2-shard / `ISTA` `ngram/` layouts cleanly; `planner.rs` unifies local and remote HTTP Range profiling for all 5 GGUF architectures, emits a drafter-specific error on `--model dfly-*.gguf`, rejects unsupported `(tensor_class, ggml_type)` pairs with tensor name + type, and accounts SafeTensors `DFlash2` bytes on GGUF targets; `genie model ls` shows accurate architecture, quant, `+vision`, and drafter badges.
      Verify: `cargo test -p genie`

#### Wave 6 — Documentation Refactor & Living Knowledge Base Back-Propagation

- [x] **T12 · Extract `docs/models.md` (Apple Silicon UMA Tiers), Slim `docs/serve.md`, & Back-Propagate Metal KB**
      Blocked by: T10, T11
      Owns: `docs/models.md`, `docs/serve.md`, `docs/README.md`, `README.md`, `.agents/skills/genie-metal-kernels-overview/**`, `.agents/skills/genie-model-bringup/**`
      Acceptance: `docs/models.md` ships the complete Apple Silicon UMA tier matrix (`16`, `24`, `32–36`, `48`, `64`, `96–128`, `192+` GiB), MLX vs GSQ-RCO decision guide, and per-model `genie plan` / `serve` / `attach` runbooks (including GGUF + SafeTensors `DFlash2` examples); `docs/serve.md` removes verbose per-model sections and cross-links `docs/models.md`; `docs/README.md` and `README.md` register `docs/models.md`; every file and heading-anchor Markdown link across `docs/`, `README.md`, `tools/*/README.md`, and `.agents/skills/` resolves; every `genie` command in `docs/models.md` parses against clap; newly verified Metal 3.1/Metal 4 GGML kernel findings are recorded in `.agents/skills/genie-metal-kernels-overview/`.
      Verify: `make lint && make test && python3 hack/lib/verify-specs.py`

### Test Plan

[x] I/we understand the owners of the involved components may require updates to existing tests to make this code solid enough prior to committing the changes necessary to implement this enhancement.

#### Prerequisite testing updates

- Record a per-variant `(tensor_class, ggml_type)` header census fixture across all four target model repos (`Swift-Qwen4`, `Hy4.1-Flash`, `NemoChonk`, `Muse-Glimmer`) and verify planner fail-fast rejection on synthetic unsupported pairs (e.g. a `Q5_0` dense tensor naming the tensor and type).
- Add a cross-crate block geometry consistency test verifying `block_elements` and `block_bytes` agree across `blocks::gguf::GgmlType`, `metal::nn::GgmlWeightFormat`, and `metal::nn::GgmlMoeFormat` for every active format.
- Audit `tools/verify` for any hard-coded length assumptions on `GgmlWeightFormat::ALL` (`8 -> 16`) and `GgmlMoeFormat::ALL` (`11 -> 12`) before registering new verification suites.

#### Unit tests

Every added unit of code must have deterministic unit-test coverage with negative controls. Target coverage per crate (to be updated with measured figures after implementation):

- `crates/models/blocks`: `2026-12-30` - `target >= 90%` on new `gguf.rs` (`mmproj` dual-key fallback, `is_dfly_filename_hint`, `inspect_dfly_gguf`, `Q1_0` round-trip, unknown `ggml_type` rejection) and `gguf_tokenizer.rs` (`tekken-num3` code/CJK/JSON/control-token parity, `UnsupportedPreTokenizer` rejection).
- `crates/metal` & `tools/verify`: `2026-12-30` - `100%` format coverage across all 8 new dense formats + `Q1_0` MoE + 2-matrix `ClampedSquaredRelu` MoE at `M ∈ {1, 2, 8, 9, 17, 63, 65, 128}`, odd-block `stride % 4 == 2`, base offset `> 4 GiB`, N-tail, Metal 3.1 and Metal 4, plus `0x7E00` NaN-tail pre-fill negative control and `MTL_DEBUG_LAYER=1` param-struct size validation.
- `crates/models/qwen4`: `2026-12-30` - `target >= 90%` on new `ple.rs` (`BF16`/`Q8_0`/`IQ4_NL` row gather vs CPU FP64 dequant, byte-budgeted Clock-LRU eviction, truncated shard / wrong `head_dim` `InvalidShape` negative control).
- `crates/models/hy4_flash`: `2026-12-30` - `target >= 90%` on GGUF config/weights/engram/`mmproj`/`DFly2.1` (`schema_version = 2`, `fuse012`, rank-128 correction head, fail-closed on `schema_version = 3` or unknown fusion, load-time norm mean rejection, first-layer RoPE permutation probe).
- `crates/models/mistral_large5`: `2026-12-30` - `target >= 90%` on `nemochonk` GGUF config/weights/lazy `pixtral` `mmproj` (`0 B` UMA text-only assertion, 2-matrix `MoeSlotPool` byte sizing, load-time norm mean rejection, RoPE/NoPE probe).
- `crates/models/muse_glimmer`: `2026-12-30` - `target >= 90%` on `muse-glimmer` GGUF config/weights/`mmproj` (split SWA-2048/NoPE, `logit_scale` + softcap negative control, load-time norm mean rejection, RoPE probe).
- `crates/models/dflash2`: `2026-12-30` - `target >= 90%` on `MetalVocabHead::Ggml` / `EmbedWeight::Ggml` (`split_u64` offset, zero duplicate weight copy, non-MTP `target_layer_ids` check, off-by-one `vocab_size` and MTP-layer-index rejection).
- `crates/genie`: `2026-12-30` - `target >= 90%` on `hub.rs` (`Swift` 2-shard, `ISTA` shard-1 + `ngram/`, `dfly` exclusion from variant list, `--no-speculative` skipping drafter download, `Engram` PLE classification) and `planner.rs` (local vs remote Range parity for all 5 GGUF architectures, `--model dfly-*.gguf` drafter error, `DFlash2` byte accounting).

#### Integration tests

- Synthetic multi-layer GGUF + `mmproj` end-to-end forward tests in `crates/engine` across `qwen4exp` (`BF16`/`Q8_0` PLE), `hy_v4_flash` (`Q1_0` MoE + `BF16` Engram + `DFly2.1`), `nemochonk` (2-matrix MoE + `pixtral`), and `muse-glimmer` (split SWA/NoPE + `muse-glimmer-1.5`).
- Cold Tier namespace isolation tests: verify switching PLE format (`BF16` vs `Q8_0`), quant variant, or `mmproj` on/off forces a cache miss, while replaying the identical configuration hits.
- Cross-format hybrid speculation integration tests: verify GGUF backbone + synthetic BF16 SafeTensors `DFlash2` produces tokens strictly equal to the target verify-path argmax across `qwen4exp`, `nemochonk`, and `muse-glimmer`, and verify explicit `--speculative` fails closed while auto-discovery fails open with a logged reason.
- Documentation validation tests: anchor-level internal Markdown link check across `docs/`, `README.md`, `tools/*/README.md`, and `.agents/skills/` (with a broken-anchor negative control), plus clap CLI parse validation of every `genie` command snippet in `docs/models.md`.

#### e2e tests

Run on the local Apple Silicon Apple10 (`64 GiB` UMA, macOS `26.x`) host after pre-flight disk cleanup (`df -h /`, `genie model rm`, `cargo clean`):

- **Swift-Qwen4-35B-A3B (`ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF:IQ3_XXS`)**: `genie plan`, `genie serve`, `genie generate --image`, teacher-forced top-1 parity (`cos_sim >= 0.9999`) vs `llama.cpp`, and hybrid `--speculative-hf RadixArk/Qwen4-35B-A3B-Dflash2` lossless verification.
- **Hy4.1-Flash (`ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF:IQ2_S` and `:IQ2_XXS`)**: `genie plan`, full-resident `64 GiB` startup with SSD-streamed `Hy4.1-flash-Engram-BF16.gguf`, `mmproj` image prompt, `dfly-Hy4.1-flash-Q8_0.gguf` / `BF16` speculative decode, and `> 2048` DSA sparse-regime parity vs `llama.cpp`.
- **NemoChonk-Nano-95B-A7B-Preview (`ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF:IQ3_XXS`)**: full-resident `64 GiB` startup (`34.5 GiB` weights), lazy `pixtral` `mmproj` (`0 B` UMA on text-only), `[THINK]`/`[TOOL_CALLS]` serving, parity vs `llama.cpp`, and hybrid `--speculative-hf TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`.
- **Muse-Glimmer-1.5-30B (`ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF:IQ3_XXS`)**: text (`> 2048` SWA crossing), image/video `mmproj`, `<atem:...>` tool-call parsing, parity vs `llama.cpp`, and hybrid `--speculative-hf meta-models/Muse-Glimmer-1.5-30B-assistant`.
- Perturbation negative control: perturb one quantized expert/linear weight block on a test fixture and confirm the parity harness detects the divergence.

## Alternatives

1. **Split into two sequential specs (MoE-only Wave 1 for `Swift-Qwen4` + `Hy4.1-Flash`, then Wave 2 for Dense low-bit kernels + `NemoChonk` + `Muse-Glimmer`)** — Rejected by user decision in favor of one unified spec covering all four high-value GGUF families and `docs/models.md` together, with wave-based parallel execution in the Implementation Plan.
2. **Add native GGUF `dflash` and `mtp` drafter loaders alongside SafeTensors `DFlash2`** — Rejected to avoid duplicating weight loaders and verification surfaces in `crates/models/dflash2` and `mistral_large5`. Cross-format GGUF backbone + SafeTensors `DFlash2` covers `Swift-Qwen4`, `NemoChonk`, and `Muse-Glimmer` through one `TargetVocabulary` seam, while `Hy4.1-Flash` uses its bundled `dfly-*.gguf` because no `DFlash2` drafter exists for it.
3. **Also onboard `Qwen3.8-27B` GGUF and MoE K-quant builds (`Q2_K`/`Q3_K`/`Q4_K`/`Q5_K`)** — Rejected because `Qwen3.8-27B` trails `Muse-Glimmer-1.5-30B` and `Swift-Qwen4-35B-A3B` on agentic benchmarks at similar footprint, and IQ MoE builds outperform K-quant MoE builds at smaller size.
4. **Keep per-model execution notes inside [docs/serve.md](../docs/serve.md)** — Rejected because [docs/serve.md](../docs/serve.md) mixes generic CLI/HTTP reference with verbose per-model subsections and buries UMA-tier selection rules.

## Open Questions

None. Scope, build/test environment, speculation strategy, multimodal `mmproj` coverage, `hub.rs` `dfly` handling, design cross-check findings, and documentation split are confirmed.
