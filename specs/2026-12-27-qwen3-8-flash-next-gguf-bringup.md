# Spec: Qwen3.8-Flash-Next GSQ-RCO GGUF Bring-Up

Status: Shipped
Type: Feature

## Summary

Add native zero-copy GGUF v3 inference for `qwen4exp` (`Qwen3.8-Flash-Next`) to Genie by extending [crates/models/qwen4](../crates/models/qwen4/), adding model-agnostic GGML Metal kernels in [crates/metal](../crates/metal/), and adding native `--model-hf <owner>/<repo>[:<variant>]` GGUF variant selection and download in [crates/genie/src/hub.rs](../crates/genie/src/hub.rs). Support [ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF) (`IQ1_M`, 256 pruned experts, `29.6 GB` resident backbone + `28.8 GB` SSD-streamed `IQ4_NL` PLE shard) as the primary build, alongside three unpruned 512-expert siblings (`IQ3_S`, `IQ3_XXS`, `IQ2_XS`) from [ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) and the shared multimodal vision projector (`mmproj-Qwen3.8-Flash-Next-BF16.gguf`, `907.5 MB`). Run on Apple M2 Ultra (`apple8`, Metal 3.1) and Apple M5 Max (`apple10`, Metal 4) with `100.0%` greedy token parity against `llama.cpp` and higher end-to-end `AgentX` throughput.

## Motivation

### Goals

- **Target users**: Apple Silicon developers running `genie plan`, `genie generate`, `genie serve`, `genie start`, `genie attach`, and `genie eval-ppl` on 64 GiB (Apple M5 Max, `apple10`) and 192 GiB (Apple M2 Ultra, `apple8`) Macs, and Genie maintainers expanding community GGUF coverage.
- **Unlock expert-pruned and unpruned `qwen4exp` GGUF builds without offline conversion**: Load standard 2-shard GGUF v3 releases directly via page-aligned `MAP_PRIVATE` zero-copy `mmap` for Shard 1 while streaming Shard 2 (`per_layer_token_embd.weight`, `28.8 GB`, `IQ4_NL`) from NVMe SSD through a bounded compressed `90 B/row` host Clock-LRU.
- **Enable first-class `--model-hf <owner>/<repo>[:<variant>]` GGUF downloads**: Replace the current `HfDownloadError::GgufOnlyRepo` refusal with a pure-file-tree GGUF variant selector that handles both subdirectory-per-quant repos (such as `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_XXS`) and flat multi-quant repos (such as `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF:IQ1_S`), automatically downloading only the selected variant's shards plus any required shared PLE/Engram and `mmproj` files.
- **Reuse `crates/models/qwen4` end to end**: `Qwen3.8-Flash-Next` (`qwen4exp`, 48 layers) shares the exact architecture of `Qwen4-35B-A3B` (`qwen4_moe`, 40 layers): 36 Gated DeltaNet (`GDN`, sigmoid output gate) layers, 12 Qwen Sparse Attention (`QSA`, `indexer_budget = 2048`, `indexer_compress_ratio = 4`) layers, 4-stream gated hyper-connections (`hc_count = 4`, `hc_lowrank = 320`), Layer-1 Per-Layer N-gram Embedding (`PLE`, `ngram_size = 3`, `heads_per_ngram = 8`, `ple_conv_kernel_size = 4`, `ple_embed_dim = 2560`), 3D interleaved MRoPE, and a 27-layer Qwen3-VL ViT (`out_hidden_size = 2560`). Extending `crates/models/qwen4` avoids duplicating ~25,000 lines of verified runtime, prefix-cache, Cold Tier, and vision code.
- **Close Genie's model-agnostic GGML kernel gaps**: Add Metal 3.1 (Apple7–Apple9) and Apple10+ Metal 4 `matmul2d` kernels for dense `Q6_K`, `Q4_K`, `IQ4_XS`, `IQ4_NL`, `IQ3_S`, and `Q2_0` (plus `IQ4_XS`/`IQ3_S` embedding gather), and grouped MoE `IQ3_XXS`, `IQ3_S`, `IQ4_XS` (`gate_up`) and `IQ4_NL`, `Q2_0` (`down`, `K = 640`). These additions unlock all four target builds plus mainstream community `Q4_K`/`Q6_K`/`IQ4_XS`/`IQ4_NL` GGUF models.
- **Deliver exact text and multimodal parity**: Achieve `100.0%` greedy token agreement (`temp = 0`) against `llama.cpp` (`fd36a77cf`) on text and image prompts across `Coder IQ1_M`, `IQ3_S`, `IQ3_XXS`, and `IQ2_XS`.
- **Maximize `AgentX` performance on Apple M2 Ultra**: Combine Genie's zero-copy GGML kernels, `90 B/row` compressed `IQ4_NL` PLE host Clock-LRU with async SSD read-ahead, QSA `_r8` tile-union block-sparse attention, demand-paged KV/Indexer arenas, and 3-track prefix cache + SSD Cold Tier to beat `llama.cpp` on `AgentX` (`semianalysis_cc_traces_weka_062126`).
- **Back-propagate hardware findings**: Record verified Apple8 and Apple10 kernel measurements, `Q2_0` vs `IQ*` ALU/bandwidth trade-offs, and gotchas into [`.agents/skills/genie-metal-kernels-overview/SKILL.md`](../.agents/skills/genie-metal-kernels-overview/SKILL.md) and [`.agents/skills/genie-model-bringup/SKILL.md`](../.agents/skills/genie-model-bringup/SKILL.md).

### Non-Goals

- Linking `libggml` or `libggml-metal` via C/C++/Objective-C++ FFI.
- Adopting load-time bulk GPU repacking into a planar binary format (`MDGG0001`-style as in `splash`).
- Relying on Hugging Face Docker/OCI `/v2/.../manifests/<tag>` endpoints for GGUF variant resolution.
- Implementing dense `Q3_K`, `Q4_0`, or `Q5_0` kernels needed only by the unpruned `Q2_0` build (`66.4 GB`, additive later).
- Implementing `qwen4exp` MTP or standalone DFlash2 GGUF drafters in v1 (tracked for follow-up once verified 256E/512E GGUF drafters stabilize).
- Implementing dynamic INT8 activation quantization for GGML kernels in v1 (evaluate as a separate Apple10 follow-up after baseline parity and profiling).
- Mutating existing tuned SafeTensors/MLX kernels or dispatch cutoffs in [crates/metal](../crates/metal/) or regressing `Qwen4-35B-A3B` SafeTensors paths.

## Proposal

Extend Genie's existing GGUF v3 foundation ([crates/models/blocks/src/gguf.rs](../crates/models/blocks/src/gguf.rs), [crates/models/blocks/src/gguf_tokenizer.rs](../crates/models/blocks/src/gguf_tokenizer.rs), and [crates/metal](../crates/metal/)) and plug `qwen4exp` GGUF directly into [crates/models/qwen4](../crates/models/qwen4/) and [crates/engine/src/qwen4_resident.rs](../crates/engine/src/qwen4_resident.rs). Recognize split Shard 2 (`per_layer_token_embd.weight`) as an external NVMe-only PLE shard so only Shard 1 (`29.6–54.8 GB`) maps zero-copy into GPU UMA while Shard 2 stays on SSD behind a bounded compressed `90 B/row` host Clock-LRU. Add native `--model-hf <owner>/<repo>[:<variant>]` GGUF variant selection in [crates/genie/src/hub.rs](../crates/genie/src/hub.rs), add the missing model-agnostic GGML dense, embedding, and grouped MoE Metal 3.1 + Metal 4 kernels, wire `mmproj-Qwen3.8-Flash-Next-BF16.gguf` into `Qwen4Vision`, and benchmark `AgentX` plus anti-collapse coding accuracy against `llama.cpp` on Apple M2 Ultra.

### User Stories

#### Story 1
As an Apple Silicon developer (M2 Ultra 192 GiB or M5 Max 64 GiB), I want `genie plan`, `genie generate`, and `genie serve` to load `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF` (and unpruned `IQ3_S`, `IQ3_XXS`, `IQ2_XS` builds plus `mmproj-Qwen3.8-Flash-Next-BF16.gguf`) directly without offline conversion and without wiring the `28.8 GB` PLE shard into GPU UMA, so that I get `100.0%` greedy token parity against `llama.cpp` on text and image inputs.

#### Story 2
As a Genie CLI user pulling multi-quant GGUF repositories from Hugging Face, I want `--model-hf <owner>/<repo>[:<variant>]` (for example `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF`, `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_XXS`, or `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF:IQ1_S`) to download only the requested variant's shards plus its shared PLE/Engram and `mmproj` files, so that I never download hundreds of gigabytes of unneeded variants or hand-craft `hf download --include` globs.

#### Story 3
As a long-horizon coding-agent evaluator, I want `tools/bench` to run `AgentX` (`semianalysis_cc_traces_weka_062126`) on Apple M2 Ultra comparing Genie against `llama.cpp`, so that Genie's zero-copy GGML kernels, compressed `IQ4_NL` PLE SSD streaming + async prefetch, QSA block-sparse attention, and 3-track prefix cache + SSD Cold Tier deliver higher throughput and lower TTFT than `llama.cpp`.

#### Story 4
As a Genie maintainer, I want all new GGML kernels (`Q6_K`, `Q4_K`, `IQ4_XS`, `IQ4_NL`, `IQ3_S`, `Q2_0`, `IQ3_XXS`), split-shard PLE loading, and GGUF Hub variant selection to remain strictly model-agnostic and verified under `make verify` and `--negative-control`, so that existing SafeTensors/MLX models do not regress and future GGUF architectures reuse the same primitives.

### Core Features & Acceptance Criteria

1. **Native `--model-hf <owner>/<repo>[:<variant>]` GGUF Variant Selection & Download ([crates/genie/src/hub.rs](../crates/genie/src/hub.rs))**:
   - Extend `HfRepoSpec` parsing to accept an optional `:variant` selector (`<owner>/<repo>[:<variant>][/<subdir>][@<revision>]`) while preserving existing SafeTensors `<owner>/<repo>[/<subdir>][@<revision>]` behavior unchanged.
   - Implement a pure-file-tree GGUF variant resolver (modeled on `splash`'s `select_gguf`, zero OCI manifest dependency) over the Hugging Face repository file list:
     - **Single-variant GGUF repo** (for example `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF` containing only `IQ1_M/*-0000{1..2}-of-00002.gguf` + `mmproj-Qwen3.8-Flash-Next-BF16.gguf`): auto-selects the sole variant when `:variant` is omitted.
     - **Subdirectory-per-quant GGUF repo** (for example `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_XXS`): matches the subdirectory name case-insensitively and downloads all split shards inside that directory plus any root-level shared `mmproj` (preferring `BF16` over quantized when multiple exist) and shared PLE/Engram file if not already included as a split shard.
     - **Flat multi-quant GGUF repo** (for example `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF:IQ1_S`): groups root `.gguf` backbone files by split prefix, strips the shared common prefix (or matches `-<variant>` / `.<variant>` suffix case-insensitively), and downloads only that variant's split shards plus root shared PLE/Engram and `mmproj` files.
     - **Ambiguous or unknown variant**: fails fast with an actionable error listing every selectable `:VARIANT` and its total size in GiB without downloading any shard.
   - Store downloaded GGUF files in the standard HF Hub cache snapshot layout, return a structured `ResolvedHfModel { primary_path, ple_path, mmproj_path }` cleanly to `genie plan`, `genie generate`, `genie serve`, `genie start`, and `genie attach`, widen `RealModelLoader::hf_cache_key` to `(repo_id, variant, subdir, revision)` (accepting both directory and Shard 1 file paths), verify all `1..=split.count` shards on cached and `HF_HUB_OFFLINE=1` reuse, support bounded HTTP Range GGUF header inspection (`0` payload bytes fetched) for uncached `genie plan --model-hf`, and cover single-variant, flat multi-variant, subdirectory multi-variant, offline, ambiguous, and unknown-variant cases in `crates/genie` unit tests.

2. **Split-Shard PLE Discovery & GGUF `qwen4exp` Metadata / Tokenizer Support ([crates/models/blocks](../crates/models/blocks/))**:
   - Extend [gguf.rs](../crates/models/blocks/src/gguf.rs) so `GgufShardSet` validates `split.no`, `split.count`, and `split.tensors.count` over the full split set first, then partitions any PLE-only split shard (`tensors.len() == 1 && name == per_layer_token_embd.weight`, for example `...-00002-of-00002.gguf`) out of `backbone_shards()` with contiguous `0..backbone_shard_count` `shard_index` reindexing, excluding its bytes from `backbone_tensor_bytes()` while allowing explicit `--ple` to override Shard 2 cleanly (or satisfy a missing trailing PLE-only split shard when `split.tensors.count == shard1.tensor_count() + 1`).
   - Extend `inspect_mmproj_gguf` and `discover_compatible_mmproj` to support `clip.projector_type == "qwen3vl_merger"` (`spatial_merge_size` fallback when `projector.scale_factor` is absent, plus `F32`/`F16` 2D non-matrix tensors such as `v.position_embd.weight`).
   - Verify [gguf_tokenizer.rs](../crates/models/blocks/src/gguf_tokenizer.rs) `"qwen35"` / `"qwen4"` BPE profile (`ignore_merges = true`, `clean_spaces = false`, no double-BOS, `<|im_start|>`/`<|im_end|>`/`<|endoftext|>`/`<|image_pad|>` control tokens) produces `0` token mismatches against `llama.cpp` `llama_tokenize` across CJK, code, JSON, tool calls, and special tokens.
   - Add `ReasoningEffort::Medium` (`"medium"`) to [crates/models/qwen4/src/chat.rs](../crates/models/qwen4/src/chat.rs) and parse embedded `tokenizer.chat_template` (including `reasoning_effort` `xhigh`/`high`/`medium`/`low`, `enable_thinking`, `preserve_thinking`, `developer` role, and XML `<tool_call>` blocks) with byte-exact parity against the GGUF template.

3. **Model-Agnostic GGML Metal 3.1 & Metal 4 Kernels ([crates/metal](../crates/metal/))**:
   - **Exact role-scoped format union across `Coder IQ1_M`, `IQ3_S`, `IQ3_XXS`, and `IQ2_XS`**:
     - **Dense linear & `lm_head`** (extending existing `Q8_0`, `Q5_K`): add `Q6_K`, `Q4_K`, `IQ4_XS`, `IQ4_NL`, `IQ3_S`, and `Q2_0` (`ggml_type = 42`, `64` elems / `18 B`, linear LSB-first asymmetric `{-1, 0, +1, +2} * d`). Use `16`-lane/SB (`2`-SB/warp) `nr0 = 2` `_r1` GEMV (`Q6_K`/`Q4_K`/`IQ4_XS`/`IQ3_S`), Option 1A coalesced `BM=8, BN=8, BK=256, STRIDE=264` `skinny_r8` for `2 <= M <= 8` on 256-elem super-blocks whenever `x_half` is provided (keeping `_r1` `grid.y` as the `x_half: None` fallback, and `_r4` FP32 for small-block `Q8_0`/`IQ4_NL`/`Q2_0`), plus additive `encode_ggml_gate_up_swiglu` dense shared-expert fusion (`15` `_r1`/`skinny_r8` kernels covering same-format and mixed `{Q5_K, Q6_K, Q4_K, IQ4_XS}` pairs).
     - **Embedding gather** (extending existing `Q8_0`, `Q5_K`): provide 1:1 embed gather entry points across all 8 `GgmlWeightFormat` variants (`GGML_EMBED_DISPATCH_TABLE` exhaustive) including `IQ4_XS`, `IQ3_S`, `Q6_K`, `Q4_K`, `IQ4_NL`, and `Q2_0`.
     - **Grouped MoE `gate_up` & `down`** (extending existing `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `MXFP4`): replace hardcoded `>> 8u` / `>> 5u` super-block stepping with a 3-regime `Block32` (`IQ4_NL`) / `Block64` (`Q2_0`) / `SuperBlock256` (`IQ1`..`IQ3`/`IQ4_XS`) stepper so `K = 640` `down` executes cleanly without truncation, and instantiate total `gate_up` + `down` Metal 3.1 (`0 B` TG-SRAM hardware `constant`-cache `_r16` indirect GEMV + `5,760 B` `BM = 16` `bk32_constlut_m64` with NaN-preserving clamp on unclamped `act_kind == 0` `SwiGLU`) and Apple10+ Metal 4 `matmul2d` (`4 KiB` `w_tile` + `dextents` activation DMA) kernels for `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `IQ4_NL`, and `Q2_0`. Pair with Apple8 skinny `BF16` routing (`bf16_matmul_row_f32` with widened `split_k` for `N <= 512 && K >= 4096` + `bf16_matmul_f32_mma_r8` for `M = 2..8`, `N >= 1024` + `<= 2 MiB` L2 sibling `bf16_matmul_row_pair`), non-`MxuQ4` `batched8` GDN decode (`gdn_decode_prep_f32` + `gdn_step_batched8_r1_f32`), and in-CB GPU sampling in `step_decode_lanes`.
   - Enforce Genie's 2-byte-safe `device const uchar*` + 64-bit `ulong` offset contract (`% 4 == 2` row strides, `> 4 GiB` offsets), `<= 128 B` `#[repr(C)]` `metal_params!` structs, `static constant` LUTs, `maxTotalThreadsPerThreadgroup >= 256`, and `0x7E00` NaN-tail immunity on Apple10 Metal 4 kernels.
   - Register every new kernel in [metallib.rs](../crates/metal/src/metallib.rs), [linear_dispatch.rs](../crates/metal/src/nn/linear_dispatch.rs), and [attribution.rs](../crates/metal/src/attribution.rs) (`!= KernelFamily::Other`).
   - Pass `make build metallib` with zero warnings, `MTL_DEBUG_LAYER=1`, `make verify`, and `make verify negative-control` (covering every new dense, embed, and MoE format vs FP64 CPU reference) with zero regression on existing SafeTensors/MLX and `deepseek_v4_flash` suites.

4. **`qwen4exp` GGUF Backend & `mmproj` Vision inside [crates/models/qwen4](../crates/models/qwen4/)**:
   - Parse `qwen4exp.*` GGUF KV metadata into `Qwen4Config` (supporting both 40-layer and 48-layer geometries, 256 or 512 routed experts, `num_experts_per_tok = 10`, `moe_intermediate_size = 640`, `shared_expert_intermediate_size = 640`, `hc_count = 4`, `hc_lowrank = 320`, `ple.layers`, `ple.layer_multipliers`, `ple.head_offsets`, `ple.head_vocab_sizes`, `ple.eos_token_id`, and `ple.image_token_id`).
   - Load Shard 1 via whole-shard `16 KiB`-aligned `MAP_PRIVATE` zero-copy `mmap` (`Device::buffer_zero_copy_readonly`), adding additive `GpuLinearWeight::Ggml` (plus lossless `F32`/`F16`-promoted-to-`F32` handling for small router/HC/indexer 2D weights), `StackedExpertsW13::Ggml`, and `StackedExpertsW2::Ggml` variants without altering SafeTensors/MLX fast paths. Transform GGUF `ssm_a = -exp(A_log)` into `a_log[h] = (-ssm_a[h]).ln()` (validating `ssm_a[h] < 0.0 && is_finite`), convert `blk.1.ple_conv1d.weight` (`F16` `[4, 10240]`, `80 KiB`) to `F32` at load time, allocate one shared `w_tiled` (`<= 160 MiB`, skipped on Apple10+) on `Qwen4GpuScratch` for Apple8 `M >= 320` prefill, and respect GGUF pre-folded `1 + w` norm centering (`NormWeightCentering::OneCentered`).
   - Introduce a `PleTableBackend` enum (`SafetensorsMmap` | `GgufNvmeIq4Nl`) inside [ple.rs](../crates/models/qwen4/src/ple.rs) reading `90 B/row` (`5 × 18 B` `IQ4_NL` blocks for `ple_head_dim = 160`) via per-worker-`fd` `O_RDONLY` + `F_NOCACHE` + `F_RDAHEAD = 0` `pread`, reusing `blocks::engram::RawEngramClockCache` (sized from post-weight UMA headroom so the `28.8 GB` table stays on SSD), cross-chunk async read-ahead, GPU `encode_iq4_nl_unpack_rows`, and `llama.cpp`-exact `ple.image_token_id` (`248056`) token substitution for vision embedding positions across sequential, tree-verify, readahead, and CPU paths.
   - Load `mmproj-Qwen3.8-Flash-Next-BF16.gguf` (`clip.projector_type = qwen3vl_merger`, `334` `BF16`/`F32` tensors, 27-layer ViT `1152 -> 2560`, `patch_size = 16`, `spatial_merge_size = 2`, `deepstack = []`) directly into [vision.rs](../crates/models/qwen4/src/vision.rs), interleaving `v.patch_embd.weight` (`t = 0`) and `v.patch_embd.weight.1` (`t = 1`) per `(o, c)` into row-major `[O, C, T, H, W]` (`[1152, 1536]`) and loading `F32` `v.position_embd.weight`, with auto-discovery matching `deepseek_v4_flash` and namespace-scoped Cold Tier isolation (`qwen4_layout_tag` + `startup_hotset`) when `mmproj` is present vs absent.
   - Support MoE expert streaming (`MoeSlotPrecision::RawSplit` + `F_NOCACHE` dense-trunk `pread` + `encode_ggml_moe_wave`) when a host lacks UMA for full 512-expert builds (for example `IQ3_S` `54.8 GB` on a 64 GiB Mac), while keeping `Coder IQ1_M` (`29.6 GB`) and `IQ3_S`/`IQ3_XXS`/`IQ2_XS` full-resident on 192 GiB M2 Ultra.
   - Achieve layer-by-layer hidden-state parity (`cos_sim >= 0.9999`) and `100.0%` greedy token parity (`temp = 0`) against `llama.cpp` (`fd36a77cf`) on short, medium, long (`> 4K` QSA sparse regime), multi-turn, prefix-cache/Cold-Tier replay, and multimodal image prompts.

5. **Engine, CLI, Server & Planner Integration ([crates/engine](../crates/engine/), [crates/genie](../crates/genie/), [crates/server](../crates/server/))**:
   - Auto-detect `general.architecture == "qwen4exp"` GGUF files and directories in [crates/engine/src/engine.rs](../crates/engine/src/engine.rs), [crates/genie/src/planner.rs](../crates/genie/src/planner.rs), [crates/genie/src/models.rs](../crates/genie/src/models.rs), and [crates/genie/src/main.rs](../crates/genie/src/main.rs) (including `genie generate --image` visual preflight and `genie models` `+vision` badges), routing cleanly into [qwen4_resident.rs](../crates/engine/src/qwen4_resident.rs) with zero model-branded CLI flags and skipping DFlash2 kernel compilation when speculative decoding is unconfigured on GGUF v1.
   - Account Shard 1 GPU bytes, `mmproj` GPU bytes, and external NVMe PLE Shard 2 bytes separately in `genie plan` and UMA auto-context budgeting; partition host `IQ4_NL` PLE Clock-LRU and hot prefix cache from one unified `uma_remaining` budget, report PLE host bytes in `HotCacheStats`, and shed PLE Clock-LRU under `MacOsMemoryPressure` (`Warn` / `Critical`).
   - Verify OpenAI (`/v1/chat/completions`, `/v1/responses`) and Anthropic (`/v1/messages`) endpoints, `<think>` boundaries, `reasoning_effort` (`xhigh`/`high`/`medium`/`low`), XML `<tool_call>` parsing, and multimodal image inputs end to end.

6. **`tools/bench` `AgentX` Benchmarking, Quality Checks & Docs Alignment**:
   - Register `qwen3.8-flash-next-coder-iq1m` (primary) and unpruned `qwen3.8-flash-next-{iq3s,iq3xxs,iq2xs}` entries in [tools/bench/bench/config.py](../tools/bench/bench/config.py) with `mmproj` and 2-shard GGUF download support, comparing Genie vs `llama.cpp` (`-lm mmap --lazy-mode on`) on Apple M2 Ultra across `prefill`, `decode`, `cached`, `concurrent`, `multiturn`, `vision`, and `agentx` (`semianalysis_cc_traces_weka_062126`).
   - Run `GENIE_TRACE_ATTRIBUTION` kernel breakdowns on Apple M2 Ultra (`apple8`) and Apple M5 Max (`apple10`) and run time-bounded coding/anti-collapse checks (`humaneval`, `repetition_collapse_count == 0`) to confirm usability and zero quantization-induced looping.
   - Update [docs/serve.md](../docs/serve.md), [docs/bench.md](../docs/bench.md), [tools/bench/README.md](../tools/bench/README.md), [`.agents/skills/genie-metal-kernels-overview/SKILL.md`](../.agents/skills/genie-metal-kernels-overview/SKILL.md), and [`.agents/skills/genie-model-bringup/SKILL.md`](../.agents/skills/genie-model-bringup/SKILL.md) in the same change.

### Notes / Constraints / Caveats

- **Published accuracy and capability profile**:
  - Base `Qwen/Qwen3.8-Flash-Next` (176.9B BF16, `354 GB`): SWE-bench Verified `82.80`, LiveCodeBench v6 `87.43`, AIME25 `100.00`, GPQA-Diamond `91.92`.
  - **GSQ-RCO Coder** (`IQ1_M`, 256/512 experts, `29.6 GB` resident + `28.8 GB` SSD PLE = `58.4 GB`, effective `1.89 bpw`, updated 2026-10-17): SWE-bench Verified `79.20` (`95.7%`), LiveCodeBench v6 `87.43` (`100.0%`), calibrated on `sci-code`, `OpenThoughts3-1.2M`, `GAIA`, and `the_cauldron`. Known trade-off: strong on English coding and agentic tool use, but degraded on general factual recall and long non-English/bilingual sessions.
  - **Unpruned GSQ-RCO siblings** (512 experts, shared `28.8 GB` SSD PLE): `IQ3_S` (`54.8 GB` resident, AIME25 `100.00`, GPQA-D `92.93`, LCB v6 `86.86`), `IQ3_XXS` (`47.0 GB` resident, AIME25 `100.00`, GPQA-D `91.41`, LCB v6 `86.29`), and `IQ2_XS` (`39.2 GB` resident, AIME25 `96.67`, GPQA-D `87.37`, LCB v6 `83.43`).
  - Methods: GSQ ([arXiv:2604.18556](https://arxiv.org/abs/2604.18556)) and RCO ([arXiv:2605.00649](https://arxiv.org/abs/2605.00649)).
- **Target hardware envelopes**:
  - **Apple M2 Ultra (`apple8`, 60-core GPU, `800 GB/s`, `192 GiB` UMA, `~144 GiB` default wired limit)**: Easily holds `Coder IQ1_M` (`29.6 GB`) or any unpruned sibling (`39.2–54.8 GB`) plus `mmproj` (`0.91 GB`) fully resident in GPU UMA with `> 80 GiB` remaining for long-context KV/Indexer pages, hot prefix cache, and a bounded host `IQ4_NL` PLE Clock-LRU.
  - **Apple M5 Max (`apple10`, 40-core GPU, `64 GiB` UMA, Metal 4)**: Runs `Coder IQ1_M` (`29.6 GB`) full-resident with SSD-streamed PLE; runs local builds, `make verify`, Metal 4 `matmul2d` benchmarks, and synthetic parity tests.
- **Reference architectures audited**:
  - [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (`fd36a77cf`, MIT): zero-copy `mmap` + native GGML Metal 3/4 shaders for all 10 formats including `Q2_0 = 42`, lazy `mmap` PLE + `llama_prefetch_rows`, full `qwen4exp.cpp` reference graph.
  - [incoai/splash](https://github.com/incoai/splash) (`9b9c018a`, `v1.9.2`): load-time `F_NOCACHE` `pread` + GPU `gguf_repack.metal` into 64-row 3-plane `MDGG0001` buffers, SSD-streamed `SparseRowStore` with GPU-overlapped prefetch, pure-file-tree `select_gguf` `:VARIANT` resolution, and Apple10 dynamic INT8 activation `matmul2d` prefill.
  - [erfanzar/inferrax](https://github.com/erfanzar/inferrax) (`122c14f`, `v0.1.1`): SafeTensors and `.rax` only (no GGUF/GGML quant support); implements `qwen4` GDN/QSA/HC/PLE on SafeTensors.
- **Two-byte row-stride & 64-bit offset invariants**: `per_layer_token_embd.weight` (`IQ4_NL`, `K = 160 -> 90 B/row`) has `% 4 == 2` row stride, and `Q2_0` / `IQ4_NL` / `Q6_K` / `IQ*` tensors can sit at `32 B`-aligned offsets above `4 GiB`. Keep every GGML kernel reading `device const uchar*` with `ulong` byte offsets and 2-byte-safe packed loads.
- **No magic-constant tuning**: Derive every tile size, TG-SRAM budget, PLE Clock-LRU capacity, and Metal 3/4 dispatch cutoff from hardware geometry and measured benchmarks.

### Boundaries

- **Always:** Keep [crates/metal](../crates/metal/) and [crates/models/blocks](../crates/models/blocks/) strictly model-agnostic (zero `qwen4*` names in `crates/metal`). Enforce `#![forbid(unsafe_code)]` outside vetted `mmap` modules. Mirror every Metal constant buffer with a `#[repr(C)]` `metal_params!` struct (`<= 128 B`) sized by `size_of::<T>()`. Use `_r<rows>` for row counts `<= 15` and `_m<tile>` only for matrix tiles `>= 16`. Run `make build metallib`, `make lint`, `make test`, and `make verify && make verify negative-control` before landing. Back-propagate verified hardware findings into `.agents/skills/genie-metal-kernels-overview/`.
- **Ask first:** Adding any external Cargo crate dependency, changing public `crates/engine` or CLI flags beyond `--model-hf <owner>/<repo>[:<variant>]` and existing `--model` / `--gguf-shard` / `--ple` / `--mmproj` surfaces, deleting files on `<apple8-ssh-host>`, or modifying macOS `sysctl` limits.
- **Never:** Link `libggml` via FFI, mutate tuned SafeTensors/MLX kernels or cutoffs in place, map the `28.8 GB` `IQ4_NL` PLE shard resident into GPU UMA, auto-download all variants of a multi-quant GGUF repo when `:variant` is omitted, edit external reference repositories, or commit host paths, IP addresses, credentials, or timestamps.

### Risks and Mitigations

- **GGUF `ssm_a` sign/exponent mismatch (`-exp(A_log)` vs `A_log`), `F32`/`F16` router truncation, and `ReasoningEffort::Medium` rejection** → Transform `a_log[h] = (-ssm_a[h]).ln()` (asserting `ssm_a[h] < 0.0 && is_finite`), support lossless `F32`/`F16`-promoted-to-`F32` 2D linear weights in `GpuLinearWeight`, add `ReasoningEffort::Medium` to `qwen4::chat`, and cover all three in `tests/gguf_parity.rs`.
- **`qwen3vl_merger` `mmproj` rejected by `inspect_mmproj_gguf` or Conv3D `t = 0/1` channel scrambling** → Extend `inspect_mmproj_gguf` for `spatial_merge_size` and `F32` 2D `v.position_embd.weight`, interleave `v.patch_embd.weight` (`t = 0`) and `.1` (`t = 1`) per `(o, c)` into `[O, C, T, H, W]` (`[1152, 1536]`), wire `qwen4exp` GGUF into `genie generate --image` preflight, and guard with an asymmetric `(C=3, T=2)` unit test.
- **Hardcoded `>> 8u` super-block stepping truncating `K = 640` MoE `down` and Apple8 `_r4` VGPR / `skinny_r8` / `w_tiled` prefill cliffs** → Implement a 3-regime `Block32` (`IQ4_NL`, `grid_y = K / 32`) / `Block64` (`Q2_0`) / `SuperBlock256` stepper, keep `_r16` MoE GEMV on `0 B` TG-SRAM hardware `constant` cache, use `16`-lane/SB `_r1` GEMV and Option 1A coalesced `BM=8, BN=8, BK=256` `skinny_r8` for `2 <= M <= 8` on 256-elem super-blocks when `x_half` is provided (keeping `_r1` `grid.y` as the `x_half: None` fallback, and `_r4` for small-block formats), add `encode_ggml_gate_up_swiglu` dense shared-expert fusion, allocate one shared `w_tiled` (`<= 160 MiB`, skipped on Apple10+) on `Qwen4GpuScratch`, and test `Q6_K` (`d@208`), `IQ3_XXS` (`* 0.5f`), `IQ3_S` (`ushort[512]` LUT + `1 + 2*sc4`), `IQ4_XS` (`ls - 32`), and `Q2_0` against golden `llama.cpp` `fd36a77cf` fixtures.
- **Per-layer mixed-precision combinations (`ffn_gate_exps`/`ffn_up_exps` paired with `ffn_down_exps` in `IQ4_NL`/`Q2_0`)** → Parameterize `StackedExpertsW13::Ggml` and `StackedExpertsW2::Ggml` independently per layer (`GgmlMoeFormat`) and instantiate total `gate_up`+`down` kernels.
- **Split-shard PLE (`split.no = 1`, `split.count = 2`) breaking `backbone_shards()` UMA exclusion or `--ple` override** → Validate `split.*` over the full split set first, then partition PLE-only split shards out of `backbone_shards()` with contiguous `shard_index` reindexing while tracking split-embedded PLE vs explicit `--ple` separately so `--ple` overrides Shard 2 without `DuplicateTensor` and satisfies missing Shard 2 when `split.tensors.count == shard1.tensor_count() + 1`.
- **Flat multi-quant HF snapshot collisions, uncached `genie plan --model-hf`, and offline mode** → Return `ResolvedHfModel { primary_path, ple_path, mmproj_path }`, widen `RealModelLoader::hf_cache_key` with `variant`, verify all `1..=split.count` shards on cached/`HF_HUB_OFFLINE=1` reuse, use bounded HTTP Range GGUF header fetches (`0` payload bytes) for uncached `genie plan --model-hf`, and refuse ambiguous specs with a sized GiB table.
- **Cold Tier namespace collision (`mmproj` vs `--no-vision`) and unshed PLE Clock-LRU under macOS memory pressure** → Include external `mmproj` identity in `qwen4_layout_tag` and `startup_hotset`, partition `IQ4_NL` PLE Clock-LRU and hot prefix cache from one unified `uma_remaining` budget, and shed PLE Clock-LRU inside `on_memory_pressure()`.
- **Regressing existing `Qwen4-35B-A3B` SafeTensors/MLX throughput or parity** → Keep all new GGML paths behind additive enum variants (`GpuLinearWeight::Ggml`, `StackedExperts*::Ggml`, `PleTableBackend::GgufNvmeIq4Nl`) with zero edits to existing SafeTensors/MLX inner loops, and run full `cargo test -p qwen4` regression checks.
- **Bilingual/long-session repetition collapse or `AgentX` context-overflow traps on Coder `IQ1_M`** → Validate both `Coder IQ1_M` and unpruned `IQ3_XXS`/`IQ3_S` on `tools/bench` (`AgentX` + time-bounded `humaneval` with `repetition_collapse_count` tracking) and verify `qwen4` 3-track prefix cache + Cold Tier exact restore parity.

## Design Details

### Commands

- **Local build, lint, unit & Apple10 Metal 4 verification host**: Apple M5 Max (`apple10`, `40`-core GPU, `64 GiB` UMA).
- **Remote Apple8 verification & `AgentX` benchmark host**: `<apple8-ssh-host>` (Apple M2 Ultra, `60`-core `apple8` GPU, `192 GiB` UMA, accessed via SSH).

```sh
# Rebuild embedded Metal libraries (Metal 3.1 + Apple10 Metal 4) with zero warnings
make build metallib

# Spec, lint, unit, and shipped Metal kernel verification gates
python3 hack/lib/verify-specs.py
make lint
make test
make verify && make verify negative-control

# Focused per-crate and Metal validation checks
cargo test -p blocks --test gguf_loader
MTL_DEBUG_LAYER=1 cargo test -p metal --test test_ggml_linear --test test_ggml_moe
MTL_DEBUG_LAYER=1 cargo test -p qwen4
cargo test -p engine --lib qwen4
cargo test -p genie

# Run Genie directly from Hugging Face Hub with native GGUF variant selection
genie plan --model-hf ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF
genie serve --model-hf ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_XXS --host 127.0.0.1 --port 8080

# Run Genie directly on a local 2-shard Qwen3.8-Flash-Next GGUF + optional mmproj
genie generate --model <qwen3.8-flash-next-shard-1-or-dir> --prompt "Implement an iterative quicksort in Rust." --max-tokens 128

# AgentX benchmark comparison on Apple M2 Ultra
python3 tools/bench/run.py --models qwen3.8-flash-next-coder-iq1m --engines genie,llama.cpp --suites agentx
```

### Project Structure

Existing workspace modules extended by this spec:

```text
crates/
├── metal/
│   ├── kernels/
│   │   ├── nn_ggml_dequant.{metal,family}          # Add Q6_K/Q4_K/IQ4_XS/IQ4_NL/IQ3_S/Q2_0 N-paneled F16 tiled dequant
│   │   ├── nn_ggml_linear.{metal,family}           # Add Q6_K/Q4_K/IQ4_XS/IQ4_NL/IQ3_S/Q2_0 GEMV (_r1/_r4), skinny (_r8), _m64, 1:1 embed gather
│   │   ├── nn_ggml_linear_tensor.{metal,family,tensor} # Apple10 Metal 4 matmul2d for Q6_K/Q4_K/IQ4_XS/IQ4_NL/IQ3_S/Q2_0
│   │   ├── nn_ggml_moe.{metal,family}              # Add IQ3_XXS/IQ3_S/IQ4_XS (gate_up) + IQ4_NL/Q2_0 (down) Metal 3.1 kernels
│   │   └── nn_ggml_moe_tensor.{metal,family,tensor}    # Apple10 Metal 4 matmul2d for new MoE GGML formats
│   └── src/
│       ├── metallib.rs                             # Register new GGML kernel manifests & dual-tier eligibility
│       ├── attribution.rs                          # Map every new GGML kernel to its true KernelFamily
│       └── nn/{ggml_linear.rs,linear_dispatch.rs,moe.rs} # Rust dispatchers & exhaustive dispatch tables
├── models/
│   ├── blocks/src/{gguf.rs,gguf_tokenizer.rs}      # Split-shard PLE detection & qwen35/qwen4 BPE parity tests
│   └── qwen4/src/
│       ├── config.rs                               # Qwen4Config::from_gguf_shard_set (qwen4exp.* metadata)
│       ├── weights.rs                              # MAP_PRIVATE GGUF loader, GpuLinearWeight::Ggml, F16 ple_conv1d load
│       ├── ple.rs                                  # PleTableBackend: compressed 90 B/row IQ4_NL NVMe PLE, Clock-LRU & image_token_id substitution
│       ├── vision.rs                               # mmproj-Qwen3.8-Flash-Next-BF16.gguf loader into existing 27L ViT
│       ├── chat.rs                                 # GGUF tokenizer & embedded chat_template wiring
│       └── model.rs                                # Additive StackedExpertsW13/W2::Ggml & GGML linear/embed dispatch
├── engine/src/{engine.rs,qwen4_resident.rs,startup_log.rs} # qwen4exp GGUF routing, unified UMA/PLE budget, startup summary
├── genie/src/{hub.rs,main.rs,planner.rs,models.rs} # --model-hf <repo>[:<variant>] GGUF selector, qwen4exp discovery & planning
tools/
├── verify/src/kernels/ggml_suites.rs               # Deterministic FP64 parity, NaN-tail & --negative-control for new GGML formats
└── bench/bench/{config.py,models.py,runner.py}    # Qwen3.8-Flash-Next Coder & unpruned catalog + AgentX harness arms
```

### Code Style

Follow [AGENTS.md](../AGENTS.md): `#![forbid(unsafe_code)]` outside vetted `mmap`, `UpperCamelCase` acronyms (`GgmlQ6K`, `GgmlQ4K`, `GgmlIq4Xs`, `GgmlIq4Nl`, `GgmlIq3S`, `GgmlIq3Xxs`, `GgmlQ2_0`), `_r<rows>` for row counts `<= 15`, `_m<tile>` strictly for matrix tiles `>= 16`, typed `<Subject>Error` enums, and additive weight enum variants (real snippet from [crates/models/qwen4/src/weights.rs](../crates/models/qwen4/src/weights.rs)):

```rust
/// Metal GPU weight handle for a linear projection (`BF16`, `Q{4,5,6,8}G64`, Apple10 `MxuQ4`,
/// or Apple10 64-column `PlanarBf16`).
pub enum GpuLinearWeight {
    Bf16 {
        out_features: usize,
        in_features: usize,
        weight: Buffer,
    },
    AffineG64(GpuAffineWeight),
    MxuQ4(MxuQ4Weight),
    PlanarBf16(PlanarBf16Weight),
}
```

Existing reusable touchpoints referenced in this spec: [crates/models/blocks/src/gguf.rs](../crates/models/blocks/src/gguf.rs), [crates/models/blocks/src/gguf_tokenizer.rs](../crates/models/blocks/src/gguf_tokenizer.rs), [crates/models/qwen4/src/model.rs](../crates/models/qwen4/src/model.rs), [crates/models/qwen4/src/ple.rs](../crates/models/qwen4/src/ple.rs), [crates/models/qwen4/src/vision.rs](../crates/models/qwen4/src/vision.rs), [crates/models/deepseek_v4_flash/src/engram.rs](../crates/models/deepseek_v4_flash/src/engram.rs), [crates/metal/src/nn/ggml_linear.rs](../crates/metal/src/nn/ggml_linear.rs), [crates/metal/src/nn/moe.rs](../crates/metal/src/nn/moe.rs), [crates/genie/src/hub.rs](../crates/genie/src/hub.rs), [specs/2026-12-25-deepseek-v4-1-flash-gguf-bringup.md](2026-12-25-deepseek-v4-1-flash-gguf-bringup.md), and [specs/2026-12-26-metal4-ggml-matmul2d.md](2026-12-26-metal4-ggml-matmul2d.md).

### Implementation Plan

Wave parallelism summary: `T0`/`T1`/`T2` run in parallel (Wave 0); `T3` and `T4` run in parallel (Wave 1); `T5` and `T6` run in parallel (Wave 2); `T7` then `T8` integrate engine, server, and CLI (Wave 3); `T9` then `T10` run live M2 Ultra / M5 Max verification, `AgentX` benchmarks, docs, and living-KB updates (Wave 4). Parallel tasks own strictly disjoint paths.

- [x] **T0 · Wave-0 `blocks::gguf` split-PLE partitioning, `qwen3vl_merger` `mmproj` & `qwen35`/`qwen4` tokenizer parity**
      Blocked by: None
      Owns: `crates/models/blocks/src/gguf.rs`, `crates/models/blocks/src/gguf_tokenizer.rs`, `crates/models/blocks/tests/gguf_loader.rs`
      Gate: review
      Acceptance: Validate `split.no`, `split.count`, and `split.tensors.count` over the full split set first, then partition PLE-only split shards (`tensors.len() == 1 && name == per_layer_token_embd.weight`) out of `backbone_shards()` with contiguous `0..backbone_shard_count` `shard_index` reindexing so `backbone_tensor_bytes()` excludes Shard 2 (`28.8 GB`), explicit `--ple` overrides Shard 2 cleanly without `DuplicateTensor`, and Shard 1 + explicit `--ple` loads cleanly when Shard 2 is absent and `split.tensors.count == shard1.tensor_count() + 1`. Extend `inspect_mmproj_gguf` / `discover_compatible_mmproj` for `clip.projector_type == "qwen3vl_merger"` (`spatial_merge_size` fallback and `F32`/`F16` 2D non-matrix tensors like `v.position_embd.weight`). Verify `gguf_tokenizer` `"qwen35"`/`"qwen4"` BPE matches `llama.cpp` `fd36a77cf` with `0` mismatches across CJK, code, JSON, tool calls, and special tokens.
      Verify: `cargo test -p blocks --test gguf_loader && cargo test -p deepseek_v4_flash --lib && cargo clippy -p blocks --all-targets -- -D warnings`

- [x] **T1 · Native `--model-hf <owner>/<repo>[:<variant>]` GGUF selector & Range-header planner seam**
      Blocked by: None
      Owns: `crates/genie/src/hub.rs`
      Gate: review
      Acceptance: Extend `HfRepoSpec` with optional `:variant` (`<owner>/<repo>[:<variant>][/<subdir>][@<revision>]`) enforcing strict syntax validation (reject empty `:variant`, URI schemes, `owner/repo@rev:variant`, conflicting `:variant` + `/subdir`). Implement pure-file-tree GGUF variant selection (filtering `mmproj*`, `*ple*`/`*engram*`, and `*dspark*`/`*dflash*` before backbone prefix stripping) supporting single-variant auto-select, subdirectory-per-quant (`:IQ3_XXS`), flat multi-quant (`:IQ1_S`), and fast-fail GiB variant listing with `0 B` downloaded on ambiguous/unknown specs. Return `ResolvedHfModel { primary_path, ple_path, mmproj_path }`, verify all `1..=split.count` shards on cached/`HF_HUB_OFFLINE=1` reuse, and provide bounded HTTP Range GGUF header inspection (`0` payload bytes fetched) for uncached `genie plan --model-hf`.
      Verify: `cargo test -p genie --lib hub::tests && cargo clippy -p genie --all-targets -- -D warnings`

- [x] **T2 · Metal 3.1 + Metal 4 GGML dense linear & embedding kernels (`Q6_K`, `Q4_K`, `IQ4_XS`, `IQ4_NL`, `IQ3_S`, `Q2_0`)**
      Blocked by: None
      Owns: `crates/metal/kernels/nn_ggml_dequant.{metal,family}`, `crates/metal/kernels/nn_ggml_linear.{metal,family}`, `crates/metal/kernels/nn_ggml_linear_tensor.{metal,family,tensor}`, `crates/metal/src/nn/ggml_linear.rs`, `crates/metal/src/nn/linear_dispatch.rs`, `crates/metal/src/metallib.rs`, `crates/metal/src/nn.rs`, `crates/metal/src/attribution.rs`, `crates/metal/tests/test_ggml_linear.rs`
      Gate: review
      Acceptance: Extend `GgmlWeightFormat` (`8` formats), `GGML_LINEAR_DISPATCH_TABLE` (`120` cells), and `GGML_EMBED_DISPATCH_TABLE` (`8` 1:1 embed gather entries) with `Q6_K` (`210 B`, `d@208`, signed `int8` `scales[16]`, `(q6-32)`), `Q4_K` (`144 B`), `IQ4_XS` (`136 B`, `ls - 32` + split-half nibbles), `IQ4_NL` (`18 B / 32`, `grid_y = K / 32`), `IQ3_S` (`110 B`, `ushort[512]` `constant` LUT, `1 + 2*sc4`, raw `signs[32]`), and `Q2_0` (`18 B / 64`, linear LSB-first `((q) - 1) * d`, 2 `BK = 32` sub-steps/block). Use `16`-lane/SB `_r1` GEMV (`Q6_K`/`Q4_K`/`IQ4_XS`/`IQ3_S`), Option 1A coalesced `BM=8, BN=8, BK=256` `skinny_r8` for `2 <= M <= 8` on 256-elem super-blocks when `x_half` is provided (keeping `_r1` `grid.y` as the `x_half: None` fallback, and `_r4` for `Q8_0`/`IQ4_NL`/`Q2_0`), and additive `encode_ggml_gate_up_swiglu` dense shared-expert fusion (`15` `_r1`/`skinny_r8` kernels including `sb256_mixed`). Implement Apple10 Metal 4 `matmul2d` (`4 KiB` `w_tile`, `dextents` DMA, `0x7E00` NaN-tail isolation, `maxTotalThreadsPerThreadgroup >= 256`), `% 4 == 2` strides (`K in {96, 160, 192, 256, 640, 768}`), `N = 324`, `> 4 GiB` offsets, golden `llama.cpp` `fd36a77cf` byte fixtures, and zero `KernelFamily::Other`.
      Verify: `make build metallib && MTL_DEBUG_LAYER=1 cargo test -p metal --test test_ggml_linear && cargo test -p metal --lib linear_dispatch`

- [x] **T3 · Metal 3.1 + Metal 4 GGML grouped MoE kernels (`IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `IQ4_NL`, `Q2_0`)**
      Blocked by: T2
      Owns: `crates/metal/kernels/nn_ggml_moe.{metal,family}`, `crates/metal/kernels/nn_ggml_moe_tensor.{metal,family,tensor}`, `crates/metal/src/nn/moe.rs`, `crates/metal/src/metallib.rs`, `crates/metal/src/nn.rs`, `crates/metal/src/attribution.rs`, `crates/metal/tests/test_ggml_moe.rs`
      Gate: review
      Acceptance: Replace hardcoded `>> 8u` / `>> 5u` super-block stepping in `nn_ggml_moe.metal` and `nn_ggml_moe_tensor.metal` with a 3-regime `Block32` (`IQ4_NL`), `Block64` (`Q2_0`), and `SuperBlock256` (`IQ1`/`IQ2`/`IQ3`/`IQ4_XS`) stepper so `K = 640` `down` executes without truncation. Instantiate total `gate_up` + `down` Metal 3.1 (`_r16` indirect GEMV, `5,760 B` `BM = 16` `bk32_constlut_m64` with NaN-preserving clamp on unclamped `act_kind == 0` `SwiGLU`) and Apple10 Metal 4 `matmul2d` (`4 KiB` `w_tile`, `0x7E00` NaN-tail isolation) kernels across `IQ3_XXS` (`* 0.5f`), `IQ3_S` (`1 + 2*sc4`), `IQ4_XS`, `IQ4_NL`, and `Q2_0`, covering both full-resident and `MoeSlotPool` `RawSplit` wave paths with zero `KernelFamily::Other` and zero warnings from `make build metallib`.
      Verify: `make build metallib && MTL_DEBUG_LAYER=1 cargo test -p metal --test test_ggml_moe && cargo test -p metal --lib metallib::tests`

- [x] **T4 · `qwen4` GGUF config, `ReasoningEffort::Medium`, `mmproj` Conv3D vision & `PleTableBackend` `IQ4_NL` seam**
      Blocked by: T0
      Owns: `crates/models/qwen4/src/config.rs`, `crates/models/qwen4/src/chat.rs`, `crates/models/qwen4/src/ple.rs`, `crates/models/qwen4/src/vision.rs`
      Gate: review
      Acceptance: Add `Qwen4Config::from_gguf_shard_set` for `qwen4exp.*` (`40L`/`48L`, `256`/`512` experts, `top_k = 10`, `moe_inter = 640`, `shared_inter = 640`, `hc_count = 4`, `hc_lowrank = 320`, `ple.*` + `ple.image_token_id = 248056`). Add `ReasoningEffort::Medium` (`"medium"`) to `qwen4::chat` and wire embedded GGUF `tokenizer.chat_template` + `blocks::gguf_tokenizer` while keeping `Qwen4-35B-A3B` unchanged. Introduce `PleTableBackend` enum (`SafetensorsMmap` | `GgufNvmeIq4Nl`) backed by `blocks::engram::RawEngramClockCache` + `QD = 16` per-worker-`fd` `F_NOCACHE` `pread` (`90 B/row`), cross-chunk async read-ahead, `encode_iq4_nl_unpack_rows`, `shed_host_cache_bytes`, and `llama.cpp`-exact `ple.image_token_id` vision-position substitution across sequential, tree-verify, readahead, and CPU paths. Load `mmproj-Qwen3.8-Flash-Next-BF16.gguf` into `Qwen4VisionTower`, interleaving `v.patch_embd.weight` (`t = 0`) and `.1` (`t = 1`) per `(o, c)` into `[O, C, T, H, W]` (`[1152, 1536]`) and loading `F32` `v.position_embd.weight`.
      Verify: `MTL_DEBUG_LAYER=1 cargo test -p qwen4 --lib config:: chat:: ple:: vision::`

- [x] **T5 · `tools/verify` GGML suites & `--negative-control` for all new dense, embed & MoE formats**
      Blocked by: T3
      Owns: `tools/verify/src/kernels/ggml_suites.rs`, `tools/verify/src/kernels.rs`
      Acceptance: Extend `ggml_dense_linear` and `ggml_moe_iq_and_router` to verify all 6 new dense/embed formats and 5 new MoE formats across Metal 3.1 and Apple10 Metal 4 against FP64/FP16 references, including `K = 640`, `% 4 == 2` (`K in {96, 160, 192, 256, 768}`), `N = 324`, `> 4 GiB` offsets, `0x7E00` NaN-tail isolation, PSO occupancy/SRAM checks, `RawSplit` waves, and `--negative-control` perturbation rejection.
      Verify: `make verify && make verify negative-control`

- [x] **T6 · `qwen4` GGUF zero-copy loader, `ssm_a` / `F32` routers, Apple8 `w_tiled` scratch & `RawSplit` MoE streaming**
      Blocked by: T3, T4
      Owns: `crates/models/qwen4/src/weights.rs`, `crates/models/qwen4/src/hc.rs`, `crates/models/qwen4/src/model.rs`, `crates/models/qwen4/src/lib.rs`, `crates/models/qwen4/tests/gguf_parity.rs`
      Gate: review
      Acceptance: Add `GpuLinearWeight::Ggml` (plus lossless `F32`/`F16`-promoted-to-`F32` handling for small router/HC/indexer 2D weights), `StackedExpertsW13::Ggml`, and `StackedExpertsW2::Ggml` via `16 KiB`-aligned `MAP_PRIVATE` zero-copy `mmap` (`NormWeightCentering::OneCentered`), transforming `a_log[h] = (-ssm_a[h]).ln()` (`ssm_a[h] < 0.0 && is_finite`) and converting `F16` `blk.1.ple_conv1d.weight` to `F32`. Allocate one shared `w_tiled` (`<= GGML_MAX_PANEL_BYTES`, skipped on Apple10 when `supports_ggml_linear_tensor()`) on `Qwen4GpuScratch` and thread it into `model.rs`, `hc.rs`, and `ple.rs`. Wire GGUF `MoeSlotPrecision::RawSplit` + `F_NOCACHE` dense-trunk `pread` + `encode_ggml_moe_wave` into `Qwen4MoeStreamState` (`100.0%` greedy parity vs `ForceResident`). Pass synthetic `qwen4exp` GGUF + `mmproj` parity tests (`tests/gguf_parity.rs`) and full SafeTensors `qwen4` regression tests under `MTL_DEBUG_LAYER=1`.
      Verify: `MTL_DEBUG_LAYER=1 cargo test -p qwen4`

- [x] **T7 · `crates/engine` & `crates/server` `qwen4exp` GGUF resident, ColdTier `mmproj` namespace & PLE pressure shedding**
      Blocked by: T6
      Owns: `crates/engine/src/engine.rs`, `crates/engine/src/qwen4_resident.rs`, `crates/engine/src/startup_log.rs`, `crates/engine/tests/qwen4_gguf_resident.rs`, `crates/server/src/**`
      Gate: review
      Acceptance: Route `general.architecture == "qwen4exp"` GGUF paths in `detect_model_family` / `is_qwen4_directory` into `Qwen4Resident`, skipping DFlash2 kernel compilation when speculative decoding is unconfigured on GGUF v1. Include external `mmproj` identity in `qwen4_layout_tag` and `startup_hotset` so Cold Tier namespaces isolate `mmproj` active vs `--no-vision`. Partition `IQ4_NL` PLE Clock-LRU and hot RAM prefix cache from one unified `uma_remaining` budget, report PLE host bytes in `HotCacheStats`, and shed PLE Clock-LRU inside `on_memory_pressure()` (`Warn` / `Critical`). Verify OpenAI (`/v1/chat/completions`, `/v1/responses`) and Anthropic (`/v1/messages`) support `ReasoningEffort::Medium`, `<think>`, XML `<tool_call>`, and multimodal image requests on `qwen4exp` GGUF.
      Verify: `cargo test -p engine --lib qwen4 && cargo test -p engine --test qwen4_gguf_resident && cargo test -p server`

- [x] **T8 · `crates/genie` CLI, architecture-routed GGUF planner, `--model-hf :variant` wiring & `+vision` badges**
      Blocked by: T1, T7
      Owns: `crates/genie/src/main.rs`, `crates/genie/src/planner.rs`, `crates/genie/src/models.rs`, `crates/genie/src/adapter.rs`
      Gate: review
      Acceptance: Dispatch `ModelProfile::from_local_gguf`, `ModelProfile::from_hf_spec` (via `T1`'s HTTP Range GGUF header fetch), `read_local_config_context_hint`, `validate_mmproj_for_local_model`, and `genie generate --image` visual preflight by `general.architecture` (`"deepseek41"` vs `"qwen4exp"`), separating Shard 1 GPU bytes, `mmproj` GPU bytes, and external NVMe PLE Shard 2 bytes. Wire `ResolvedHfModel { primary_path, ple_path, mmproj_path }` through `plan`/`generate`/`serve`/`start`/`attach`, widen `RealModelLoader::hf_cache_key` to `(repo_id, variant, subdir, revision)` (accepting both directories and Shard 1 paths in `lookup_cached_snapshot`), and forward `GgufAuxOptions` on `ModelSource::HfRepo`. Update `detect_gguf_quant_label` (byte-dominant MoE format) and `genie models` `+vision` badge for `qwen4exp`.
      Verify: `cargo test -p genie && make lint`

- [x] **T9 · `tools/bench` catalog & live M2 Ultra / M5 Max parity, `AgentX` benchmarks & attribution**
      Blocked by: T5, T8
      Owns: `tools/bench/bench/config.py`, `tools/bench/bench/models.py`, `tools/bench/bench/runner.py`, `tools/bench/tests/**`
      Acceptance: Register `qwen3.8-flash-next-coder-iq1m` (primary) and `qwen3.8-flash-next-{iq3s,iq3xxs,iq2xs}` in `tools/bench` with 2-shard subdir GGUF + root `mmproj` download and `llama.cpp` (`-lm mmap --lazy-mode on`) arm wiring. On `<apple8-ssh-host>` (Apple M2 Ultra) and local Apple M5 Max: verify layer-by-layer (`cos_sim >= 0.9999`) and `100.0%` greedy token parity (`temp = 0`) against `llama.cpp` (`fd36a77cf`) on short, medium, long (`> 4K` QSA), multi-turn, Cold Tier replay, and multimodal image prompts for `Coder IQ1_M` (plus unpruned `IQ3_XXS`/`IQ3_S` spot parity). Collect `GENIE_TRACE_ATTRIBUTION=kernel` on Apple8 and Apple10, beat `llama.cpp` on M2 Ultra `AgentX` (`semianalysis_cc_traces_weka_062126`), and pass time-bounded `humaneval` anti-collapse eval (`repetition_collapse_count == 0`).
      Verify: `make test harness && python3 tools/bench/run.py --models qwen3.8-flash-next-coder-iq1m --engines genie,llama.cpp --suites agentx --dry-run`

- [x] **T10 · Documentation alignment & living Metal / Bring-Up KB back-propagation**
      Blocked by: T9
      Owns: `docs/serve.md`, `docs/bench.md`, `tools/bench/README.md`, `.agents/skills/genie-metal-kernels-overview/**`, `.agents/skills/genie-model-bringup/**`, `specs/2026-12-27-qwen3-8-flash-next-gguf-bringup.md`
      Acceptance: Update `docs/serve.md`, `docs/bench.md`, and `tools/bench/README.md` with `--model-hf <owner>/<repo>[:<variant>]`, `qwen4exp` GGUF/`mmproj` usage, and `tools/bench` catalog entries. Back-propagate `[MEASURED]` Apple8 and Apple10 numbers for `Q6_K`, `Q4_K`, `IQ4_XS`, `IQ4_NL`, `IQ3_S`, `IQ3_XXS`, and `Q2_0` (including `Q2_0` vs `IQ*` trade-offs, `K = 640` `Block32`/`Block64` stepping, and gotchas/refutations) into `.agents/skills/genie-metal-kernels-overview/` and `.agents/skills/genie-model-bringup/`. Pass all repository gates cleanly.
      Verify: `make build metallib && make lint && make test && make verify && make verify negative-control`

### Test Plan

[x] I/we understand the owners of the involved components may require updates to existing tests to make this code solid enough prior to committing the changes necessary to implement this enhancement.

#### Prerequisite testing updates
- Export deterministic golden raw-block byte fixtures from `llama.cpp` (`fd36a77cf`) for all 7 new GGML formats (`Q6_K`, `Q4_K`, `IQ4_XS`, `IQ4_NL`, `IQ3_S`, `IQ3_XXS`, `Q2_0`) into `crates/metal/tests/` and `tools/verify/src/kernels/ggml_suites.rs`.
- Add synthetic 2-shard split-PLE `qwen4exp` GGUF and `qwen3vl_merger` `mmproj` builder helpers (with `F16` `ple_conv1d`, negative `ssm_a`, `F32` `v.position_embd.weight`, and asymmetric `(C=3, T=2)` `v.patch_embd.weight{,.1}`) in `crates/models/blocks/tests/gguf_loader.rs` and `crates/models/qwen4/tests/gguf_parity.rs`.

#### Unit tests
- `crates/models/blocks`: `2026-12-27` - target >= 90% on `gguf.rs` split-PLE partitioning, `--ple` override, `qwen3vl_merger` `mmproj` inspection, and `gguf_tokenizer.rs` `"qwen35"`/`"qwen4"` BPE reference vectors.
- `crates/metal`: `2026-12-27` - target >= 90% on `linear_dispatch.rs` 120-cell `GGML_LINEAR_DISPATCH_TABLE` + 8-cell `GGML_EMBED_DISPATCH_TABLE`, `metallib.rs` dual-tier manifests, and `attribution.rs` zero-`Other` classification.
- `crates/models/qwen4`: `2026-12-27` - target >= 85% on `config.rs` `qwen4exp.*` parsing, `chat.rs` `ReasoningEffort::Medium` + embedded GGUF template, `ple.rs` `PleTableBackend` `IQ4_NL` Clock-LRU + `ple.image_token_id` substitution, and `vision.rs` Conv3D `[O, C, T, H, W]` interleaving.
- `crates/genie`: `2026-12-27` - target >= 90% on `hub.rs` `:variant` grammar, single-variant / subdir / flat multi-quant / offline / ambiguous / unknown selection, Range-header planning, and `planner.rs` architecture-routed GGUF budgeting.
- `tools/bench`: `2026-12-27` - target >= 85% on `models.py` / `config.py` 2-shard subdir GGUF + root `mmproj` discovery and dry-run CLI generation.

#### Integration tests
- `crates/metal/tests/test_ggml_linear.rs` & `test_ggml_moe.rs` (`MTL_DEBUG_LAYER=1`): FP64/FP16 parity across all new dense, embed, and MoE formats (Metal 3.1 + Metal 4), exact `K = 640` MoE `down` (`IQ4_NL` `360 B/row`, `Q2_0` `180 B/row`), `% 4 == 2` strides (`K in {96, 160, 192, 256, 768}`), unaligned `N = 324`, `> 4 GiB` `u64` offsets, Apple10 `0x7E00` NaN-tail isolation (`BM in {16, 32, 64}`), PSO occupancy (`>= 256`) and static TG SRAM (`4,096 B` Metal 4 / `<= 9,728 B` Metal 3.1), and `RawSplit` streamed waves.
- `crates/models/qwen4/tests/gguf_parity.rs` (`MTL_DEBUG_LAYER=1`): End-to-end synthetic `qwen4exp` GGUF + `mmproj` parity verifying `ssm_a = -exp(A_log)`, `F16` `ple_conv1d`, `F32`/`F16` routers (`top_k = 10`), `ple.image_token_id` across 9 trailing tokens of dilated `conv1d`, Apple8 `w_tiled` prefill path, and `CappedBytes` `RawSplit` streaming vs `ForceResident` (`100.0%` greedy parity across `M in {1, 8, 64}`).
- `crates/engine/tests/qwen4_gguf_resident.rs` & `crates/server`: Cold Tier namespace isolation (`mmproj` active vs `--no-vision`), `MemoryPressureLevel::{Warn, Critical}` shedding both hot prefix cache and `IQ4_NL` PLE Clock-LRU, continuous batching, `ReasoningEffort::Medium`, `<think>`, XML `<tool_call>`, and multimodal HTTP requests.
- `crates/genie`: Sequential flat-repo `:IQ1_S` + `:IQ2_XXS` snapshot coexistence without `AmbiguousBackbone`, concurrent multi-variant `genie attach`, `HF_HUB_OFFLINE=1`, uncached `genie plan --model-hf` with `0` payload bytes fetched, and `genie generate --image` on `qwen4exp` GGUF.

#### e2e tests
- Local Apple M5 Max (`apple10`, `64 GiB` UMA): `make build metallib && make lint && make test && make verify && make verify negative-control`, plus Apple10 Metal 4 `matmul2d` Roofline microbenchmarks across all new formats and live `Coder IQ1_M` text + vision parity.
- Remote `<apple8-ssh-host>` (Apple M2 Ultra, `apple8`, `192 GiB` UMA): Live `Coder IQ1_M` (+ unpruned `IQ3_XXS`/`IQ3_S` spot parity) `100.0%` greedy parity vs `llama.cpp` (`fd36a77cf`) on text, long-context (`> 4K` QSA), prefix-cache/Cold-Tier replay, and image prompts; Apple8 `GENIE_TRACE_ATTRIBUTION=kernel`; `tools/bench` `AgentX` (`semianalysis_cc_traces_weka_062126`) vs `llama.cpp`; and time-bounded `humaneval` anti-collapse validation (`repetition_collapse_count == 0`).

## Alternatives

- **Create a separate `crates/models/qwen4_gguf` crate**: Rejected. `Qwen3.8-Flash-Next` (`qwen4exp`) and `Qwen4-35B-A3B` (`qwen4_moe`) share the exact same GDN, QSA block-sparse indexer, 4-stream gated HC, PLE n-gram + Conv1d, 3D MRoPE, 27-layer ViT, and 3-track Cold Tier architecture. Forking a second crate would duplicate ~25,000 lines of code and double every future maintenance and optimization bill.
- **Load-time GPU weight repacking into 64-row 3-plane buffers (`splash` `MDGG0001` approach)**: Rejected for v1. Zero-copy `MAP_PRIVATE` GGUF execution avoids multi-second cold-start repack latency and prevents 2× UMA residency spikes on 64 GiB Macs while directly extending Genie's shipped Metal 3.1 + Metal 4 GGML kernel stack.
- **Use Hugging Face Docker/OCI `/v2/.../manifests/<tag>` endpoints for `--model-hf` GGUF variant selection (`llama.cpp` approach)**: Rejected. Pure HF file-tree resolution handles custom subdirectories, shared root PLE/Engram shards, and `mmproj` pairing uniformly without depending on HF's OCI manifest layer mapping.
- **Link `libggml` / `libggml-metal` via FFI**: Rejected. Violates Genie's single-binary pure-Rust + embedded `.metallib` architecture and prevents unified continuous batching, QSA paged KV, and 3-track Cold Tier scheduling.
- **Support only `Coder IQ1_M` and omit unpruned siblings and `mmproj` vision**: Rejected. Unpruned `IQ3_S` has an identical per-tensor format histogram to `Coder IQ1_M`, `IQ3_XXS`/`IQ2_XS` require only two small dense additions (`IQ3_S`, `Q2_0` whose dequantizers are already written for MoE), and `crates/models/qwen4/src/vision.rs` already implements the exact 27-layer Qwen3-VL ViT for `mmproj-Qwen3.8-Flash-Next-BF16.gguf`.

## Open Questions

- None. All architecture, quantization-format union, `--model-hf` GGUF variant selection, `mmproj` scope, and M2 Ultra storage decisions are resolved.
