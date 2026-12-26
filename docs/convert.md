# Model Conversion

`tools/convert` converts a source checkpoint (local directory or Hugging Face repo ID) into a pure MLX-compatible quantized weight directory loadable by `genie`, `mlx-lm`, `mlx-vlm`, `omlx`, and `splash`. It supports affine group-64 quantization at 4-bit (`Q4G64`), 5-bit (`Q5G64`), 6-bit (`Q6G64`), and 8-bit (`Q8G64`), architecture-aware dynamic mixed-precision presets (`q4-dynamic`, `q5-dynamic`, `q6-dynamic`, `q8-dynamic`), per-tensor `--rule` overrides, offline AWQ activation-aware calibration (`--method awq`) with local calibration dataset caching, optional DFlash2 `--speculator` bundling, and Hugging Face Hub upload with optional collection registration (`--upload-collection`).

The default `--method rtn` local-directory path uses **Python 3.11+ standard library only**. Installing `mlx` accelerates quantization substantially (~2 minutes for large MoE checkpoints vs the slower pure-stdlib fallback). Optional dependencies (`mlx`, `mlx-lm`, `huggingface-hub`, `datasets`) are imported lazily only when installed or requested.

> Existing `mlx-community` affine group-64 checkpoints do not need conversion; pass their directory directly to `genie serve --model` or `genie generate --model`.

Run commands from the repository root with `PYTHONPATH=tools`:

```sh
PYTHONPATH=tools python3 tools/convert/cli.py <subcommand> ...
```

## Subcommands

### `convert`

Convert a local directory or Hugging Face repo into a quantized output directory:

```sh
PYTHONPATH=tools python3 tools/convert/cli.py convert \
  --source <model-dir|org/model> \
  --out <output-dir> \
  [--preset <q4|q4-dynamic|q5|q5-dynamic|q6|q6-dynamic|q8|q8-dynamic>] \
  [--bits <4|5|6|8>] \
  [--group-size 64] \
  [--rule <pattern>:<4|5|6|8|bf16>]... \
  [--method <rtn|awq>] \
  [--calibration-data <preset|path|hf:org/dataset>] \
  [--calibration-samples <n>] \
  [--calibration-seq-len <n>] \
  [--calibration-cache-dir <dir>] \
  [--speculator <dir|org/drafter>] \
  [--no-mtp | --keep-mtp] \
  [--upload-repo <owner/name>] \
  [--upload-collection <owner/slug>] \
  [--hf-token <token>] \
  [--upload-private] \
  [--upload-commit-message <msg>] \
  [--manifest <toml>]
```

| Flag | Default | Description |
| --- | --- | --- |
| `--source <dir\|hf-repo>` | required | Read-only local checkpoint directory or Hugging Face repo ID (`org/model`, downloaded lazily via `huggingface_hub`) |
| `--out <dir>` | required | Output directory (must not exist or must be empty) |
| `--manifest <toml>` | auto-selected by `model_type` | Quantization manifest TOML (`mode = "affine"`, `group_size = 64`): [manifest.toml](../tools/convert/manifest.toml), [manifest_qwen4.toml](../tools/convert/manifest_qwen4.toml), [manifest_minicpm5.toml](../tools/convert/manifest_minicpm5.toml), [manifest_inkling2.toml](../tools/convert/manifest_inkling2.toml), [manifest_clover.toml](../tools/convert/manifest_clover.toml), [manifest_cohere_asr_v2.toml](../tools/convert/manifest_cohere_asr_v2.toml), [manifest_muse_glimmer.toml](../tools/convert/manifest_muse_glimmer.toml), or [manifest_mistral_large5.toml](../tools/convert/manifest_mistral_large5.toml) |
| `--preset <name>` | `q4` (or manifest default when `--manifest` is passed) | Precision preset: `q4`, `q4-dynamic`, `q5`, `q5-dynamic`, `q6`, `q6-dynamic`, `q8`, or `q8-dynamic` |
| `--bits <4\|5\|6\|8>` | preset/manifest | Override the base bit width (`4`, `5`, `6`, or `8`) |
| `--group-size <64>` | `64` | Quantization group size (must be `64`) |
| `--rule <glob>:<target>` | none | Repeatable per-tensor override where `<target>` is `4`, `5`, `6`, `8`, or `bf16` (later rules override earlier ones) |
| `--method <rtn\|awq>` | `rtn` | Quantization method: `rtn` (round-to-nearest, stdlib-only) or `awq` (offline activation-aware scale folding via MLX) |
| `--calibration-data <spec>` | `tulu3` | Calibration preset (`tulu3`, `bartowski-v3`, `pile-val`, `neuralmagic`), local `.txt`/`.jsonl` path, or `hf:<org/dataset>` |
| `--calibration-samples <n>` | `256` | Number of calibration samples to load/cache for AWQ |
| `--calibration-seq-len <n>` | `1024` | Max tokens per calibration sample during AWQ forward passes |
| `--calibration-cache-dir <dir>` | `$GENIE_CONVERT_CACHE/calibration` or `~/.cache/genie-convert/calibration` | Local directory for cached calibration datasets |
| `--speculator <dir\|hf-repo>` | none | Optional DFlash2 drafter directory or HF repo ID bundled into `<out>/speculator/` (drops `mtp.*` by default unless `--keep-mtp` is set) |
| `--no-mtp` | `false` | Drop native `mtp.*` multi-token prediction weights even when no drafter is bundled |
| `--keep-mtp` | `false` | Retain native `mtp.*` multi-token prediction weights alongside `--speculator` / `--bundle-drafter` to emit a dual-speculator checkpoint (mutually exclusive with `--no-mtp`) |
| `--upload-repo <owner/name>` | none | Validate `<out>` and upload it to Hugging Face Hub via lazy `huggingface_hub.HfApi` |
| `--upload-collection <owner/slug>` | none | Optional Hugging Face collection slug (e.g. `gpustack/genie`) to register `--upload-repo` into via `add_collection_item` |
| `--hf-token <token>` | `$HF_TOKEN` / `$HUGGING_FACE_HUB_TOKEN` / cached login | Optional Hugging Face token for gated `--source`/`--speculator` downloads and `--upload-repo` uploads (never logged or written to output files) |
| `--upload-private` | `false` | Create or target a private Hugging Face Hub repository when `--upload-repo` is set |
| `--upload-commit-message <msg>` | auto summary | Optional commit message for Hugging Face Hub `upload_folder` |

#### Precision Presets

Uniform presets (`q4`, `q5`, `q6`, `q8`) quantize all manifest-selected weights at one bit width (`-q4g64`, `-q5g64`, `-q6g64`, `-q8g64`). Dynamic mixed-precision presets (`q4-dynamic`, `q5-dynamic`, `q6-dynamic`, `q8-dynamic`, emitting `*-mixed-g64.safetensors`) tailor per-module precision to each architecture:

- **`mistral_large5`** ([manifest_mistral_large5.toml](../tools/convert/manifest_mistral_large5.toml), adapter [`tools/convert/convert/models/mistral_large5.py`](../tools/convert/convert/models/mistral_large5.py)):
  - Converts both Mistral Megatron checkpoints (`params.json` + `consolidated.safetensors.index.json` + `tekken.json`) and canonical HF/MLX `mistral_large5` sources into validated mixed `affine` + `mxfp4` packages: deterministically folds Megatron's `72`-sublayer `hybrid_layer_pattern` (`32` GDP `M`, `8` NoPE Sparse-MQA `*`, `28` LatentMoE `E`, `4` dense FFN `-`) into `40` canonical layers, applies optional block-32 `qscale_weight` FP8 E4M3FN rounding on non-expert `BF16` trunk weights, permutes Megatron Pixtral `wq`/`wk` interleaved RoPE rows into HF NeoX layout, preserves `LICENSE.md` verbatim, and synthesizes a portable `tokenizer.json` (zero `trust_remote_code`, all `1,000` Tekken special slots `0..999` + `+1000` BPE offset), `tokenizer_config.json`, pure-Jinja2 `chat_template.jinja`, `preprocessor_config.json`, and `processor_config.json`.
  - **Lossless native OCP `MXFP4` passthrough**: streamingly stacks routed experts (`switch_mlp.{w1,w2}`) as canonical `U32 [E, out, in / 8]` + `U8 [E, out, in / 32]` (`mode = "mxfp4"`, `bits = 4`, `group_size = 32`, zero `.biases`, rejecting `UE8M0 == 0xFF`) across **all** presets without dequantizing or re-quantizing.
  - **`q4-dynamic`** (`4bit-dynamic`): `Q6G64` trunk (`self_attn.*`, dense FFN `mlp.{w1,w2}`, `shared_experts.*`, `routed_expert_{down,up}_proj`); `Q8G64` boundary (`embed_tokens`, `lm_head`); lossless `MXFP4` experts.
  - **`q5-dynamic`** / **`q6-dynamic`** (`5bit-dynamic`): `Q8G64` trunk + `Q8G64` boundary + lossless `MXFP4` experts.
  - **`q8-dynamic`** (`8bit-dynamic`): `Q8G64` trunk + `BF16` boundary (`embed_tokens`, `lm_head`) + lossless `MXFP4` experts.
  - **BF16 / FP32 (preserved across all presets)**: `vision_tower.*`, `multi_modal_projector.*`, all RMSNorms, wide-residual logits (`*_wide_residual.*`, `wide_residual_readout.read_logit`), GDP parameters (`conv1d.weight`, `A_log`, `dt_bias`, `o_norm.weight`, `w_decay_beta.weight`), DSA indexer norms & `wk`/`weights_proj`, MoE routers & `router_biases`, and `mtp.{eagle_linear,norm*}`. Supports `--method rtn|awq`, `--preserve-sensitive <gates|sensitive|trunk|non-expert>`, and `--speculator` / `--no-mtp` / `--keep-mtp`.
- **`muse_glimmer`** ([manifest_muse_glimmer.toml](../tools/convert/manifest_muse_glimmer.toml), adapter [`tools/convert/convert/models/muse_glimmer.py`](../tools/convert/convert/models/muse_glimmer.py)):
  - **`q4-dynamic`** / **`q5-dynamic`** / **`q6-dynamic`** / **`q8-dynamic`**: converts `meta-models/Muse-Glimmer-1.5-30B` BF16 shards into `gpustack/Muse-Glimmer-1.5-30B-MLX-{4,5,8}bit-dynamic` (`Q4G64` FFNs in `q4-dynamic` to retain Apple9+ ANE eligibility), preserving `model.vision_tower.*`, `model.vision_adapter.*`, `model.vision_projection.weight`, and all RMSNorm weights in `BF16`, handling unaligned source shards (`data_base % 16 == 8`), and bundling `meta-models/Muse-Glimmer-1.5-30B-assistant` under `<out>/speculator/` via `--speculator`. Supports `--method awq` and `--preserve-sensitive <gates|sensitive|trunk>`.
- **`qwen4_moe`** ([manifest_qwen4.toml](../tools/convert/manifest_qwen4.toml)):
  - **`q4-dynamic`**: `switch_mlp.*` routed experts & PLE `ngram_embedding.*` at `Q4G64`; QSA/GDN/shared-expert/PLE projections at `Q6G64`; `embed_tokens`, `lm_head`, QSA `indexer.index_qk_proj`, GDN `in_proj_{a,b}`, `shared_expert_gate`, and hyper-connections (`*_hyper_connection.*`, `hyper_connection_mixer.*`) at `Q8G64`.
  - **`q5-dynamic`** / **`q6-dynamic`**: `switch_mlp.*` & PLE `ngram_embedding.*` at `Q5G64` / `Q6G64`; all trunk, hyper-connection, and boundary projections at `Q8G64`.
  - **`q8-dynamic`**: routed experts, PLE, trunk, and hyper-connections at `Q8G64`; `embed_tokens`, `lm_head`, QSA `indexer.index_qk_proj`, GDN `in_proj_{a,b}`, and `shared_expert_gate` preserved in BF16.
  - **BF16 (preserved)**: `vision_tower.*`, MoE routers (`mlp.gate`), all norms, `A_log`, `dt_bias`, and `conv1d.weight`.
  - **Qwen4 Clef / SystemOne decision checkpoints (`Cloudflare/clef-2`, `q4-dynamic` / `q5-dynamic` / `q8-dynamic`)**: pass through `processor_config.json` (with generalized JSON-object `processor_config.json` validation for VLM/decision checkpoints when `preprocessor_config.json` is absent), tolerate absent `chat_template.jinja` / `generation_config.json`, copy `joint_head_config.json` and `joint_head.safetensors` verbatim in BF16 outside `model.safetensors.index.json` `weight_map`, drop `mtp.*`, synthesize `tokenizer.json` from `tiktoken.model`, validate `joint_head.*` headers and hidden-size alignment, and emit a `4-track` SystemOne `/v1/systemone` model card.
- **`minicpm5_moe`** ([manifest_minicpm5.toml](../tools/convert/manifest_minicpm5.toml)):
  - **`q4-dynamic`**: routed `switch_mlp.*` at `Q4G64`; dense MLP, attention, and `shared_experts.*` at `Q6G64`; `embed_tokens` and `lm_head` preserved in BF16.
  - **`q5-dynamic`** / **`q6-dynamic`**: routed `switch_mlp.*` at `Q5G64` / `Q6G64`; dense MLP, attention, and `shared_experts.*` at `Q8G64`; `embed_tokens` and `lm_head` preserved in BF16.
  - **`q8-dynamic`**: routed, dense, shared, and attention projections at `Q8G64`; `embed_tokens` and `lm_head` preserved in BF16.
  - **BF16 (preserved)**: norms and MoE routers (`mlp.gate.weight`, `mlp.gate.e_score_correction_bias`).
- **`qwen3_5`** ([manifest.toml](../tools/convert/manifest.toml)):
  - **`q4-dynamic`**: `embed_tokens`, `lm_head`, and GDN `in_proj_{a,b}` at `Q8G64`; full `self_attn.*_proj`, first/last MLP, and GDN `out_proj` at `Q6G64`; remaining quantized text projections at `Q4G64`; norms, `A_log`, `dt_bias`, `conv1d`, and `model.visual.*` preserved in BF16.
  - **`q5-dynamic`** / **`q6-dynamic`** / **`q8-dynamic`**: monotonic mixed-precision ladder up to BF16 boundary & GDN gates on `q8-dynamic`.
  - **Clef / SystemOne decision checkpoints (`Cloudflare/clef-flash`)**: pass through `processor_config.json`, tolerate absent `chat_template.jinja` / `generation_config.json`, copy `joint_head_config.json` and `joint_head.safetensors` verbatim in BF16 outside `model.safetensors.index.json` `weight_map`, validate `joint_head.*` headers and hidden-size alignment in `validate`, and generate a SystemOne `/v1/systemone` model card.
- **`inkling2_loop`** ([manifest_inkling2.toml](../tools/convert/manifest_inkling2.toml)):
  - **`q4-dynamic`** / **`q5-dynamic`** / **`q6-dynamic`** / **`q8-dynamic`**: routed MoE experts at base bits, attention projections promoted (`Q6G64`/`Q8G64`), boundary embed/unembed at `Q8G64` (or BF16 on `q8-dynamic`), vision tower & loop controllers preserved in BF16.
- **`clover_moe`** ([manifest_clover.toml](../tools/convert/manifest_clover.toml), adapter [`tools/convert/convert/models/clover.py`](../tools/convert/convert/models/clover.py)):
  - **`q4-dynamic`**: routed experts `switch_mlp.*` at `Q4G64`; BD-GDN (`linear_attn.{in_proj_qkv,in_proj_z,out_proj}`), full GQA (`self_attn.{q,k,v,o}_proj`), and `shared_expert.*` trunk at `Q6G64`; `embed_tokens` & `lm_head` at `Q8G64`.
  - **`q5-dynamic`** / **`q6-dynamic`**: routed experts `switch_mlp.*` at `Q5G64` / `Q6G64`; BD-GDN/GQA/shared trunk and `embed_tokens` / `lm_head` at `Q8G64`.
  - **`q8-dynamic`**: routed experts and trunk at `Q8G64`; `embed_tokens` and `lm_head` preserved in BF16.
  - **BF16 / FP32 (preserved across all presets)**: `conv_right_weight`, `bd_softmax_logit_scale`, `bd_softmax_history_bias`, `bd_softmax_history_c`, MoE routers (`mlp.gate.weight`), `mlp.shared_expert_gate.weight`, `in_proj_a`, `in_proj_b`, `conv1d.weight`, `A_log`, `dt_bias`, and all norms.
- **`cohere_asr_v2`** ([manifest_cohere_asr_v2.toml](../tools/convert/manifest_cohere_asr_v2.toml), adapter [`tools/convert/convert/models/cohere_asr_v2.py`](../tools/convert/convert/models/cohere_asr_v2.py)):
  - **`q4-dynamic`**: encoder Macaron FFNs at `Q4G64`; encoder self-attention and pointwise convolutions (`pointwise_conv{1,2}.weight`) at `Q6G64`; decoder trunk at `Q8G64`. On compact encoders (`encoder_config.hidden_size <= 1024`, such as 24-layer `cohere-transcribe-2.0-nano`), CTC-stem Macaron FFNs (`encoder.layers.0..=word_timestamp_layer.feed_forward*.*_proj.weight`) are promoted to `Q5G64` and the final encoder FFN (`num_hidden_layers - 1`) to `Q6G64` to preserve CJK 10 ms frame peaks and prevent zero-Mel silence loops (`+13.9 MiB` over uniform `q4-dynamic`).
  - **`q5-dynamic`** / **`q6-dynamic`**: encoder Macaron FFNs at `Q5G64` / `Q6G64`; encoder attention, pointwise convolutions, and decoder trunk at `Q8G64`.
  - **`q8-dynamic`**: all quantized encoder and decoder projections at `Q8G64`.
  - **BF16 (preserved across all presets)**: `preprocessor.featurizer.*`, `encoder.pre_encode.*`, `conv.depthwise_conv.*`, `conv.batch_norm.*` (including 0D `I64` `num_batches_tracked`), all `*norm*` weights and 1D biases, `aux_ctc.*` alignment heads, tied `token_embedding.weight`, and `encoder_bridge.weight`.
  - **3D pointwise Conv1d & runtime packaging**: squeezes 3D `[out, in, 1]` `pointwise_conv{1,2}.weight` to 2D `[out, in]` via `VirtualTensorSpec` for affine group-64 quantization while preserving coexisting 1D additive `.bias` verbatim alongside quantized 2D `.biases`. Excludes sibling `fp8_scales.safetensors` during shard discovery, packages nested `alignment_tokenizer/{tokenizer,tokenizer_config}.json` alongside `config.json`, `generation_config.json`, `processor_config.json`, `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, and `chat_template.jinja`, and supports `--preserve-sensitive <gates|sensitive|trunk>` (`sensitive` promotes `0..=word_timestamp_layer` + final encoder FFN to `6`-bit; `trunk` promotes them to `8`-bit; `non-expert` is refused on this dense model).

Per-tensor `--rule` flags apply in order on top of the preset, e.g.:

```sh
PYTHONPATH=tools python3 tools/convert/cli.py convert \
  --source Qwen/Qwen4-35B-A3B \
  --out ./qwen4-35b-a3b-4bit-dynamic \
  --preset q4-dynamic \
  --speculator RadixArk/Qwen4-35B-A3B-Dflash2
```

#### Qwen4 Universal MLX Sanitization

When converting `qwen4_moe` / `qwen4_moe_text` checkpoints from Hugging Face BF16 sources, `tools/convert` exports directly in `mlx_lm.convert` `sanitize()` layout so `genie` (`NormWeightCentering::OneCentered`), `mlx-lm`, `mlx-vlm`, `omlx`, and `splash` all load the same checkpoint cleanly:

- **Prefix normalization**: rewrites `model.language_model.*` to `model.*` and `model.visual.*` to `vision_tower.*` (and drops `mtp.*`).
- **One-centered norms**: pre-folds `+1.0` in FP32 into the 8 zero-centered norm families (`q_layernorm`, `k_layernorm`, `q_norm`, `k_norm`, `hc_norm`, `norm_key`, `norm_query`, `norm_conv`) when converting a zero-centered source, while never shifting `linear_attn.norm.weight` (and never double-folding an already one-centered source).
- **Conv1d layout**: transposes `linear_attn.conv1d.weight` and `ple.conv1d.weight` from `[C, 1, K]` to MLX `[C, K, 1]`.
- **Streaming MoE & PLE conversion**: splits fused `mlp.experts.gate_up_proj` and `down_proj` into `mlp.switch_mlp.{gate_proj,up_proj,down_proj}`, and streams sharded flat PLE `ngram_embedding.shard_{0..N-1}` tables into per-head `ngram_embedding.{0..H-1}` tables with bounded RAM (dropping config-rebuilt hash constants).
- **Folded hyper-connections with oMLX alias parity**: concatenates `input_mix_weight_down` + `block_inject_weight` along axis 0 and mirrors per-module `config.json` quantization overrides onto `block_inject_weight` so `omlx`'s runtime split constructs matching bit widths.
- **Portable tokenizer & chat template synthesis (`tiktoken.model`-only checkpoints)**: synthesizes a Hugging Face `tokenizer.json` (`ignore_merges: true`, preserving non-monotone BPE merges) when only `tiktoken.model` is present, strips `"auto_map"` and `{% generation %}` tags, and emits a pure-Jinja2 `chat_template.jinja` fallback when neither `chat_template.jinja` nor `tokenizer_config.json["chat_template"]` is provided.

#### Clover MLX Sanitization

When converting `clover_moe` (`CloverMoeModelLM`, e.g., `Diffuspace/Clover-35B-A3B-Preview`) checkpoints with `--method rtn` (AWQ and Hadamard are not supported on `clover_moe`, and no `--speculator` is needed because Clover is self-speculative):

- **Streaming split-halves MoE conversion**: splits fused `mlp.experts.gate_up_proj` (`[E, 2*I, H]`) halves into `mlp.switch_mlp.{gate_proj,up_proj}.weight` and renames `mlp.experts.down_proj` into `mlp.switch_mlp.down_proj.weight` streamingly.
- **Zero-centered RMSNorm sanitization**: pre-folds `+1.0` in FP32 into zero-centered backbone norms (`input_layernorm`, `post_attention_layernorm`, `q_norm`, `k_norm`, `model.norm`) when converting raw Hugging Face sources, while strictly excluding one-centered `linear_attn.norm.weight` and never double-folding already-sanitized MLX checkpoints.
- **Conv1d & BD-GDN layout preservation**: transposes `linear_attn.conv1d.weight` from `[C, 1, K]` to MLX `[C, K, 1]`, keeps `linear_attn.conv_right_weight` in `[C, 1, K - 1]`, and preserves `bd_softmax_*`, `in_proj_{a,b}`, `A_log`, `dt_bias`, and router/shared-expert gates in BF16/FP32.
- **Sensitive-layer preservation**: supports `--preserve-sensitive <gates|sensitive|trunk|non-expert>` on top of any preset (`q4-dynamic`, `q5-dynamic`, `q6-dynamic`, `q8-dynamic`).

#### Proactive Sensitive-Layer Preservation (`--preserve-sensitive`)

Pass `--preserve-sensitive <gates|sensitive|trunk|non-expert>` to keep architecture-specific sensitive projections in native `BF16` (`false` override in `config.json`) on top of any preset (`preset < --preserve-sensitive < explicit --rule`):

- `gates`: MoE routers and shared-expert scalar gates (plus attention/recurrence gate projections where defined).
- `sensitive`: `gates` plus embeddings, LM head, and hyper-connection mixing projections.
- `trunk`: keeps full dense trunk/attention/recurrence/shared-expert layers in `BF16` while quantizing routed MoE experts (recommended for fine-tuned / merged-LoRA checkpoints showing `4bit` repetition collapse).
- `non-expert`: keeps all non-expert projections in `BF16` (refused on dense models such as `qwen3_5`).

#### Offline AWQ Calibration & Cache Layout

Pass `--method awq` to collect activation scales over a calibration set, grid-search per-channel AWQ factors `s = s_x^alpha`, and fold `1 / s` into upstream RMSNorm weights (`norm_offset = 1.0` for Qwen3.5) and `s` into downstream projections so zero extra runtime ops are needed.

Built-in calibration presets:

| Preset | Source |
| --- | --- |
| `tulu3` | `allenai/tulu-3-sft-mixture` (streaming chat mixture) |
| `bartowski-v3` | `lemon07r/pile-calibration-v3` (with raw `calibration_datav3.txt` fallback) |
| `pile-val` | `mit-han-lab/pile-val-backup` |
| `neuralmagic` | `neuralmagic/calibration` |

Downloaded presets and `hf:<org/dataset>` sources are cached atomically under `--calibration-cache-dir` (default `$GENIE_CONVERT_CACHE/calibration`, falling back to `~/.cache/genie-convert/calibration`):

```text
<cache-dir>/
├── tulu3-n256.jsonl       # one {"text": "..."} line per sample
└── tulu3-n256.meta.json   # source, preset, samples, sha256
```

When a non-empty cached `.jsonl` exists and matches its `.meta.json` SHA-256 digest, it is reused immediately with zero network requests.

#### Speculator Bundling (`--speculator`)

Pass `--speculator <dir|org/drafter>` to validate and bundle a DFlash2 drafter (for example `RadixArk/Qwen4-35B-A3B-Dflash2`) into `<out>/speculator/`. The converter verifies `config.json` and at least one `.safetensors` file before writing shards, copies the speculator into `<out>/speculator/`, drops `mtp.*` by default (pass `--keep-mtp` to keep `mtp.*` alongside `speculator/` for dual-speculator checkpoints where `genie` auto-selects `DFlash2` on static full-resident UMA hosts and falls back to built-in `NativeMtp` on streamed MoE hosts), and records portable metadata under `profile.json` (`"speculator"`). Once bundled, `genie serve --model <out>` auto-discovers `<out>/speculator/` out of the box.

#### Hugging Face Hub Upload (`--upload-repo`, `--upload-collection`, `upload` subcommand)

Pass `--upload-repo <owner/name>` to publish the converted output directory directly to Hugging Face Hub after conversion, and optionally `--upload-collection <owner/slug>` to add the uploaded model to a Hugging Face collection. When converting from a pre-downloaded local directory, pass `--source-repo <owner/name>` and `--speculator-source-repo <owner/name>` so the emitted `README.md` records `base_model`, `base_model_relation: quantized`, and clickable Hugging Face links:

```sh
HF_TOKEN=hf_... PYTHONPATH=tools python3 tools/convert/cli.py convert \
  --source Qwen/Qwen4-35B-A3B \
  --out ./qwen4-35b-a3b-4bit-dynamic \
  --preset q4-dynamic \
  --preserve-sensitive trunk \
  --speculator RadixArk/Qwen4-35B-A3B-Dflash2 \
  --upload-repo gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic \
  --upload-collection gpustack/genie
```

To validate and upload an already-converted directory without re-converting (for example staging privately with `--private` / `--upload-private` during quality and speed verification before making the repository public), use the standalone `upload` subcommand:

```sh
HF_TOKEN=hf_... PYTHONPATH=tools python3 tools/convert/cli.py upload \
  --out ./qwen4-35b-a3b-4bit-dynamic \
  --upload-repo gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic \
  --upload-collection gpustack/genie \
  --private
```

Safety guarantees:

- **Fail-fast repo & collection checks**: `--upload-repo` and `--upload-collection` are validated (`owner/name`) before reading or downloading the source model or creating `--out`. Passing `--upload-collection` without `--upload-repo` is refused immediately.
- **Validate-before-upload gate**: `validate_output(<out>)` runs automatically before uploading; any finding aborts the upload before contacting Hugging Face Hub.
- **Model card**: if `<out>/README.md` does not already exist, a portable MLX model card (YAML frontmatter with `library_name: mlx`, upstream license, `pipeline_tag`, `base_model`, tags; `## Original Models & License` table; `## Quantization Details` table; and `## Usage` for `genie` and `mlx_lm`/`mlx_vlm` — no host paths, timestamps, or tokens) is written before upload.
- **Collection registration**: when `--upload-collection` is passed, `api.add_collection_item(collection_slug=..., item_id=upload_repo, item_type="model", exists_ok=True)` runs right after `upload_folder` succeeds.
- **Token resolution & redaction**: `--hf-token` takes precedence over `HF_TOKEN`, then `HUGGING_FACE_HUB_TOKEN`, then local `huggingface_hub` cached login. The resolved token is also passed to `snapshot_download` for gated remote `--source` and `--speculator` repos, and is never printed, logged, or written into any output file.

#### Source Directory Requirements

- Supported architectures:
  - `mistral_large5` (`MistralLarge5ForConditionalGeneration`, text-only `MistralLarge5ForCausalLM`, and Megatron `params.json` + `tekken.json`)
  - `muse_glimmer` (`MuseGlimmerForConditionalGeneration`, e.g., `meta-models/Muse-Glimmer-1.5-30B`)
  - `cohere_asr_v2` (`CohereAsrV2ForConditionalGeneration`, e.g., `cohere-transcribe-2.0-nano` and `cohere-transcribe-2.0`)
  - `clover_moe` (`CloverMoeModelLM`)
  - `qwen4_moe` (`Qwen4MoeForConditionalGeneration`) and `qwen4_moe_text` (`Qwen4MoeForCausalLM`)
  - `minicpm5_moe` (`MiniCPM5MoEForCausalLM`)
  - `inkling2_loop` (`Inkling2LoopForConditionalGeneration`)
  - `qwen3_5` VLM (`Qwen3_5ForConditionalGeneration`) and text-only (`Qwen3_5ForCausalLM`)
  Unrelated architectures are refused before writing output.
- `model.safetensors.index.json` (plus all referenced shards) or single-file `model.safetensors`.
- Optional `SHA256SUMS`: if present, all source shards are verified before conversion; mismatches abort without writing shards.

### `validate`

Verify the pure MLX 64B-header-padded layout (zero `__genie_align_*` keys, `data_base % 64 == 0`, GPU weight `file_offset % 16 == 0`), `model.safetensors.index.json`, quantization shapes (including `mistral_large5` mixed `affine` + lossless `mxfp4` `U32`/`U8` weights/scales without `.biases` and zero `UE8M0 == 0xFF` bytes), MLX `config.json` agreement (including Qwen4 `block_inject_weight` aliases), generalized `processor_config.json` / `preprocessor_config.json` JSON-object checks on VLM and decision checkpoints, `cohere_asr_v2` nested `alignment_tokenizer/` packaging plus squeezed 2D pointwise Conv1d `.bias`/`.biases` invariants and `fp8_scales.safetensors` exclusion, optional `speculator/` bundle, optional Clef/SystemOne BF16 `joint_head_config.json` + `joint_head.safetensors` integrity (for both `qwen3_5` `clef-flash` and `qwen4_moe` `clef-2`), and index invariants of a converted output directory:

```sh
PYTHONPATH=tools python3 tools/convert/cli.py validate --out <output-dir>
```

Exits `0` if valid or `1` with findings printed to stderr.

### `profile`

Build a standalone `profile.json` from a model `config.json` and converted `index.json`:

```sh
PYTHONPATH=tools python3 tools/convert/cli.py profile \
  --config <config.json> \
  --index <index.json> \
  --out <profile.json>
```

### `dwq`

Resource-gated DWQ entry point:

```sh
PYTHONPATH=tools python3 tools/convert/cli.py dwq
```

Currently refuses with exit status `1`, reporting the unset resource inputs (`calibration_set_size`, `calibration_sequence_count`, `teacher_memory_budget`, `teacher_forward_pass_budget`) without running calibration or teacher passes.

## Output Layout

A completed `convert` run writes:

```text
<output-dir>/
├── model-00001-of-0000N-<suffix>.safetensors  # -q4g64, -q5g64, -q6g64, -q8g64, or -mixed-g64
├── ...
├── model.safetensors.index.json               # standard HF/MLX shard index (weight_map + metadata.total_size)
├── index.json                                 # converter metadata, quantization overrides, source_shards, weight_map
├── profile.json                               # architecture, layer split, norm centering, inventory, optional speculator
├── config.json                                # includes MLX "quantization" block matching shards
├── generation_config.json
├── tokenizer.json
├── tokenizer_config.json
├── chat_template.jinja                        # when present in source
├── preprocessor_config.json                   # VLM
├── video_preprocessor_config.json             # VLM
└── speculator/                                # optional DFlash2 drafter when --speculator is passed
    ├── config.json
    └── model.safetensors
```

Quantized modules are emitted as `.weight` (`U32`, packed little-endian 4/5/6/8-bit), `.scales` (`BF16`), and `.biases` (`BF16`) tensors matching `mlx.core.dequantize`. Preserved tensors are stored without quantization. Each output shard pads its safetensors JSON header with trailing ASCII spaces (`0x20`) so `data_base = 8 + header_len` is an exact multiple of 64 bytes, orders 64B/16B-aligned multi-dimensional weight tensors before small 1D tail tensors so every GPU weight tensor satisfies `file_offset % 16 == 0`, and emits **zero** `__genie_align_*` virtual padding keys.

## Verification

Validate a converted directory:

```sh
PYTHONPATH=tools python3 tools/convert/cli.py validate --out <output-dir>
```

Run the converter's unit tests:

```sh
PYTHONPATH=tools python3 -m unittest discover \
  --start-directory tools/convert/tests/unit \
  --top-level-directory tools
```
