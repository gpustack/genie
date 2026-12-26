# genie model converter

A development-only tool that converts Hugging Face safetensors source model directories (or HF repo IDs) in `BF16`, `FP16`, `FP32`, `FP8`, `NVFP4`, `MXFP4`, or `MXFP8` into quantized MLX-compatible affine group-64 weight directories for the Genie model lane.

## Status and scope

- The converter is a **development tool**. It runs only during
  development and is not shipped.
- It is **not part of the single published binary** `genie`. Nothing here
  is compiled into it and no Rust crate calls it.
- It creates **no Python binding** and adds **no Cargo workspace
  member**. `tools/convert/` is Python, so the root workspace manifest
  does not change and stays byte-identical.
- The default `--method rtn` local-directory path uses the Python 3.11+
  standard library only. Installing `mlx` accelerates quantization
  substantially (~2 minutes for large MoE checkpoints vs the slower
  pure-stdlib fallback). Optional dependencies (`numpy`, `mlx`, `mlx-lm`,
  `huggingface-hub`, `datasets`) are imported lazily only when available
  or requested by `--method awq`, remote HF sources/speculators, or remote
  calibration preset downloads.

## Supported Formats

### Source Weight Formats

| Source Format | Safetensors Dtype(s) | Scale / Block Layout | Shapes |
| :--- | :--- | :--- | :--- |
| **BF16** | `BF16` | Unquantized dense | 2D `[O, I]`, 3D `[E, O, I]` |
| **FP16** | `F16` | Unquantized dense (full-precision `F32` quant / RNE `BF16`) | 2D `[O, I]`, 3D `[E, O, I]` |
| **FP32** | `F32` | Unquantized dense (full-precision `F32` quant / RNE `BF16`) | 2D `[O, I]`, 3D `[E, O, I]` |
| **FP8** | `F8_E4M3` / `F8_E4M3FN` | 2D block-wise (`weight_scale_inv`, default `128×128` or `weight_block_size`), per-channel (`weight_scale`), or per-tensor | 2D `[O, I]`, 3D `[E, O, I]` |
| **NVFP4** | `U8` (packed E2M1) | Per-16 `F8_E4M3`/`U8` sub-block scale + `amax / outer_scale_denominator` or `weight_scale_2` | 2D `[O, I/2]`, 3D `[E, O, I/2]` |
| **MXFP4** | `U8` (packed E2M1) | OCP per-32 `U8` `UE8M0` (`*.blocks`/`*.scales`, `*_blocks`/`*_scales`, or `*.weight`/`*.weight_scales`) | 2D `[O, I/2]`, 3D `[E, O, I/2]` |
| **MXFP8** | `F8_E4M3` or `U8` | OCP per-32 `U8` `UE8M0` (`*.weight` + `*.weight_scales` / `*.scales`) | 2D `[O, I]`, 3D `[E, O, I]` |

Source companion scale tensors (`*_scale_inv`, `*_scale`, `*_scales`, `*_amax`, `*_outer_scale_denominator`, `*_scale_2`, `*_input_scale`) are consumed during decoding and excluded from verbatim output. Stale source `quantization_config` blocks are stripped from `<out>/config.json`. Any encoded source tensor assigned `:bf16` is decoded to real `BF16` bytes rather than leaking raw `F8_E4M3` or packed `U8` bytes.

### Target Output Formats & Options

| Target / Option | Values | Notes |
| :--- | :--- | :--- |
| **Quantized bit widths** | `Q4`, `Q5`, `Q6`, `Q8` (affine `group_size=64`) | Emits MLX-compatible `U32` packed weights + `BF16` `.scales`/`.biases` (or `_scales`/`_biases` for 3D MoE) |
| **Unquantized / promoted** | `BF16` | Preserved tensors + `--rule <pattern>:bf16` overrides (recorded as `false` in `config.json`) |
| **Presets** | `q4`, `q5`, `q6`, `q8`, `q4-dynamic`, `q5-dynamic`, `q6-dynamic`, `q8-dynamic` | Uniform or sensitivity-tiered mixed precision (`qwen3_5`, `inkling2_loop`, `minicpm5`, `qwen4_moe`, `clover_moe`, `cohere_asr_v2`, `muse_glimmer`, and `mistral_large5`) |
| **Sensitive-layer preservation** | `--preserve-sensitive <gates\|sensitive\|trunk\|non-expert>` | Proactively keeps sensitive layers in native `BF16` (`false` override in `config.json`) to prevent quantization collapse (`non-expert` is refused on dense models) |
| **Quantization methods** | `--method rtn`, `--method awq`, `--hadamard` | RTN (stdlib-only), offline AWQ calibration + norm folding, offline R1 block-Hadamard pre-rotation (`clover_moe` supports `--method rtn` only) |
| **Mistral Large 5 Megatron & MXFP4** | Automatic (`mistral_large5` / `MistralLarge5ForConditionalGeneration` / `params.json`) | Folds Megatron `72`-sublayer `hybrid_layer_pattern` into `40` canonical layers, passes native OCP `MXFP4` experts (`U32` + `U8` `UE8M0`, `group_size=32`, no `.biases`, zero `0xFF`) through losslessly across `q4-dynamic` (`Q6G64` trunk / `Q8G64` boundary), `q5-dynamic`/`q6-dynamic` (`Q8G64` trunk+boundary), and `q8-dynamic` (`Q8G64` trunk / `BF16` boundary), applies optional block-32 `qscale_weight` FP8 rounding, permutes Megatron Pixtral `wq`/`wk` to NeoX RoPE, and synthesizes `tokenizer.json` (`1,000` Tekken slots + `+1000` BPE offset) & `chat_template.jinja` from `tekken.json` |
| **Cohere ASR v2 packaging** | Automatic (`cohere_asr_v2` / `CohereAsrV2ForConditionalGeneration`) | Squeezes 3D `[out, in, 1]` `pointwise_conv{1,2}.weight` to 2D via `VirtualTensorSpec` with coexisting 1D `.bias` + 2D `.biases`, protects CTC-stem `0..=word_timestamp_layer` (`Q5G64`) + final encoder FFN (`Q6G64`) on compact `D <= 1024` encoders in `q4-dynamic`, preserves acoustic frontends/norms/`aux_ctc.*`/tied embeddings/`encoder_bridge` in `BF16`, excludes `fp8_scales.safetensors`, and packages/validates `alignment_tokenizer/{tokenizer,tokenizer_config}.json` |
| **Clover MLX sanitization** | Automatic (`clover_moe` / `CloverMoeModelLM`) | Streaming split-halves of `experts.gate_up_proj` into `switch_mlp.{gate_proj,up_proj}`, zero-centered RMSNorm `+1.0` fold (strictly excluding `linear_attn.norm.weight`), `[C, 1, K] -> [C, K, 1]` `conv1d` transpose, and BF16/FP32 preservation of `conv_right_weight`, `bd_softmax_*`, `in_proj_{a,b}`, and router/shared gates |
| **Speculative drafters & MTP** | `--speculator`, `--bundle-drafter`, `--no-mtp` | Bundles DFlash2 drafters into `<out>/speculator/` or `<out>/dflash2/`; auto-retains native `mtp.*` heads when no drafter is bundled (`--no-mtp` drops them) |
| **Tokenizer & chat template** | Automatic (`qwen4_moe`, `clef-flash`, `clef-2`) | Synthesizes portable Hugging Face `tokenizer.json` (`ignore_merges: true`) from `tiktoken.model`-only checkpoints, strips `auto_map` / `{% generation %}`, emits pure-Jinja2 `chat_template.jinja` when absent, and passes through + validates `processor_config.json` (allowing optional `chat_template.jinja` / `generation_config.json` on non-autoregressive decision checkpoints) |
| **Decision head preservation** | Automatic (`joint_head_config.json` + `joint_head.safetensors`) | Supports `qwen3_5` (`Cloudflare/clef-flash`) and `qwen4_moe` (`Cloudflare/clef-2`, `q4-dynamic` / `q5-dynamic` / `q8-dynamic`); copies BF16 `JointSchemaHead` assets verbatim outside `model.safetensors.index.json` `weight_map`, verifies header & hidden-size compatibility in `validate`, and emits a SystemOne `/v1/systemone` model card (`4-track` for `qwen4_moe`, `3-track` for `qwen3_5`) |
| **Model card & Hub upload** | `--source-repo`, `--speculator-source-repo`, `--upload-repo`, `--upload-collection`, `--upload-private` / `--private`, `upload` subcommand | Always emits `README.md` (`base_model`, quantization table, Genie usage); validates outputs before uploading to Hugging Face Hub (supports staged `--private` / `--upload-private` uploads prior to public release) and registering in a collection |

The upstream default divisibility test is not used: the quantization set comes only from the manifest and explicit precision rules.

## Layout

```text
tools/convert/
├── README.md
├── manifest.toml             # committed Qwen3.5 quantization manifest
├── manifest_clover.toml      # committed Clover MoE quantization manifest
├── manifest_cohere_asr_v2.toml # committed Cohere Transcribe 2.0 ASR quantization manifest
├── manifest_inkling2.toml    # committed Inkling-2-Mini quantization manifest
├── manifest_minicpm5.toml    # committed MiniCPM5 quantization manifest
├── manifest_mistral_large5.toml # committed Mistral Large 5 quantization manifest
├── manifest_muse_glimmer.toml # committed Muse-Glimmer-1.5-30B quantization manifest
├── manifest_qwen4.toml       # committed Qwen4 MoE quantization manifest
├── cli.py                    # command entry: convert, validate, upload, profile, dwq
├── convert/                  # the converter package
│   ├── __init__.py
│   ├── models/               # per-architecture adapters (qwen3_5, inkling2, minicpm5, qwen4, clover, cohere_asr_v2, muse_glimmer, mistral_large5)
│   ├── manifest.py           # parse, digest, pattern semantics, presets, preserve-sensitive & rules
│   ├── classify.py           # exclusion first, then one class per key
│   ├── reader.py             # header-only and per-tensor source reads
│   ├── nvfp4.py              # ModelOpt / Thinking Machines NVFP4 codec
│   ├── source_formats.py     # universal BF16/FP16/FP32/FP8/NVFP4/MXFP4/MXFP8 codecs
│   ├── quantize.py           # Q4/Q5/Q6/Q8 specs, BF16 & F32 quantizers, MLX transform
│   ├── hadamard.py           # offline R1 Hadamard residual pre-rotation & norm folding
│   ├── calibration.py        # named calibration presets & atomic local cache
│   ├── awq.py                # offline AWQ scale search & norm scale folding
│   ├── speculator.py         # DFlash2 --speculator / --bundle-drafter bundling
│   ├── upload.py             # Hugging Face Hub model card, validation-gated upload & collection sync
│   ├── layout.py             # CF-6 alignment arithmetic and headers
│   ├── writer.py             # single-shard CF-6 writer
│   ├── index.py              # CF-4 shard mapping and output index (with overrides)
│   ├── reconcile.py          # measured byte decomposition
│   ├── drive.py              # source-to-output conversion drive
│   ├── profile.py            # architecture gate (Qwen3.5, Inkling-2, MiniCPM5, Qwen4, Clover, Cohere ASR v2, Muse-Glimmer, Mistral Large 5) and CF-13 profile
│   └── validate.py           # CF-6/CF-7 layout, mixed-precision, tokenizer, and speculator validator
├── fixtures/
│   └── keys-1199.json        # source tensor keys, as strings
└── tests/
    ├── unit/                 # light gate: stdlib-only committed/synthetic fixtures
    └── heavy/                # heavy gate: real model, explicit
```

## Running the gates

The light gate runs offline using Python 3.11+ stdlib only. It loads no
native runtime and touches no network.

```sh
PYTHONPATH=tools python3 -m unittest discover \
    --start-directory tools/convert/tests/unit --top-level-directory tools
```

See [docs/convert.md](../../docs/convert.md) for the full CLI reference,
precision presets, AWQ calibration cache layout, and `--speculator` usage.
