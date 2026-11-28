# Model Conversion

`tools/convert` converts a BF16 source checkpoint (local directory or Hugging Face repo ID) into a quantized MLX-compatible weight directory for `genie`. It supports affine group-64 quantization at 4-bit (`Q4G64`), 6-bit (`Q6G64`), 8-bit (`Q8G64`), mixed-precision presets (`q4-dynamic`), per-tensor `--rule` overrides, offline AWQ activation-aware calibration (`--method awq`) with local calibration dataset caching, and optional DFlash2 `--speculator` bundling.

The default `--method rtn` local-directory path uses **Python 3.11+ standard library only** (accelerating with `mlx` automatically when installed). Optional dependencies (`mlx`, `mlx-lm`, `huggingface-hub`, `datasets`) are imported lazily only when requested.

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
  [--preset <q4|q4-dynamic|q6|q8>] \
  [--bits <4|6|8>] \
  [--group-size 64] \
  [--rule <pattern>:<4|6|8|bf16>]... \
  [--method <rtn|awq>] \
  [--calibration-data <preset|path|hf:org/dataset>] \
  [--calibration-samples <n>] \
  [--calibration-seq-len <n>] \
  [--calibration-cache-dir <dir>] \
  [--speculator <dir|org/drafter>] \
  [--no-mtp] \
  [--upload-repo <owner/name>] \
  [--hf-token <token>] \
  [--upload-private] \
  [--upload-commit-message <msg>] \
  [--manifest <toml>]
```

| Flag | Default | Description |
| --- | --- | --- |
| `--source <dir\|hf-repo>` | required | Read-only local checkpoint directory or Hugging Face repo ID (`org/model`, downloaded lazily via `huggingface_hub`) |
| `--out <dir>` | required | Output directory (must not exist or must be empty) |
| `--manifest <toml>` | [tools/convert/manifest.toml](../tools/convert/manifest.toml) | Quantization manifest TOML (`mode = "affine"`, `group_size = 64`) |
| `--preset <name>` | `q4` (or manifest default when `--manifest` is passed) | Precision preset: `q4`, `q4-dynamic`, `q6`, or `q8` |
| `--bits <4\|6\|8>` | preset/manifest | Override the base bit width (`4`, `6`, or `8`) |
| `--group-size <64>` | `64` | Quantization group size (must be `64`) |
| `--rule <glob>:<target>` | none | Repeatable per-tensor override where `<target>` is `4`, `6`, `8`, or `bf16` (later rules override earlier ones) |
| `--method <rtn\|awq>` | `rtn` | Quantization method: `rtn` (round-to-nearest, stdlib-only) or `awq` (offline activation-aware scale folding via MLX) |
| `--calibration-data <spec>` | `tulu3` | Calibration preset (`tulu3`, `bartowski-v3`, `pile-val`, `neuralmagic`), local `.txt`/`.jsonl` path, or `hf:<org/dataset>` |
| `--calibration-samples <n>` | `256` | Number of calibration samples to load/cache for AWQ |
| `--calibration-seq-len <n>` | `1024` | Max tokens per calibration sample during AWQ forward passes |
| `--calibration-cache-dir <dir>` | `$GENIE_CONVERT_CACHE/calibration` or `~/.cache/genie-convert/calibration` | Local directory for cached calibration datasets |
| `--speculator <dir\|hf-repo>` | none | Optional DFlash2 drafter directory or HF repo ID bundled into `<out>/speculator/` (automatically drops `mtp.*`) |
| `--no-mtp` | `false` | Drop native `mtp.*` multi-token prediction weights even when no drafter is bundled |
| `--upload-repo <owner/name>` | none | Validate `<out>` and upload it to Hugging Face Hub via lazy `huggingface_hub.HfApi` |
| `--hf-token <token>` | `$HF_TOKEN` / `$HUGGING_FACE_HUB_TOKEN` / cached login | Optional Hugging Face token for gated `--source`/`--speculator` downloads and `--upload-repo` uploads (never logged or written to output files) |
| `--upload-private` | `false` | Create or target a private Hugging Face Hub repository when `--upload-repo` is set |
| `--upload-commit-message <msg>` | auto summary | Optional commit message for Hugging Face Hub `upload_folder` |

#### Precision Presets

- **`q4`**: Uniform 4-bit (`Q4G64`, identical to committed `manifest.toml`). Shards are named `*-q4g64.safetensors`.
- **`q4-dynamic`**: Unsloth-Dynamic-inspired mixed precision over a 4-bit base (`*-mixed-g64.safetensors`):
  - **8-bit (`Q8G64`)**: `embed_tokens.weight`, `lm_head.weight`, `layers.*.linear_attn.in_proj_a.weight`, `layers.*.linear_attn.in_proj_b.weight`.
  - **6-bit (`Q6G64`)**: `layers.*.self_attn.*_proj.weight` (`q/k/v/o_proj`), `layers.0.mlp.*_proj.weight`, last layer `layers.<N-1>.mlp.*_proj.weight`, and `layers.*.linear_attn.out_proj.weight`.
  - **4-bit (`Q4G64`)**: remaining quantized text projections.
  - **BF16 (preserved)**: norms, `A_log`, `dt_bias`, `conv1d.weight`, and `model.visual.*`.
- **`q6`**: Uniform 6-bit (`Q6G64`, shards named `*-q6g64.safetensors`).
- **`q8`**: Uniform 8-bit (`Q8G64`, shards named `*-q8g64.safetensors`).

Per-tensor `--rule` flags apply in order on top of the preset, e.g.:

```sh
PYTHONPATH=tools python3 tools/convert/cli.py convert \
  --source nerkyor/Qwen3.8-27B \
  --out ./qwen3_8-27b-dynamic \
  --preset q4-dynamic \
  --rule 'lm_head.weight:8' \
  --rule '*down_proj.weight:6'
```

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

Pass `--speculator <dir|org/drafter>` to validate and bundle a DFlash2 drafter into `<out>/speculator/`. The converter verifies `config.json` and at least one `.safetensors` file before writing shards, copies the speculator into `<out>/speculator/`, and records portable metadata under `profile.json` (`"speculator"`). Once bundled, `genie serve --model <out>` auto-discovers `<out>/speculator/` out of the box.

#### Hugging Face Hub Upload (`--upload-repo`)

Pass `--upload-repo <owner/name>` to publish the converted output directory directly to Hugging Face Hub after conversion:

```sh
HF_TOKEN=hf_... PYTHONPATH=tools python3 tools/convert/cli.py convert \
  --source nerkyor/Qwen3.8-27B \
  --out ./qwen3_8-27b-dynamic \
  --preset q4-dynamic \
  --upload-repo my-org/Qwen3.8-27B-Q4-Dynamic \
  --upload-private
```

Safety guarantees:

- **Fail-fast repo check**: `--upload-repo` is validated (`owner/name`) before reading or downloading the source model or creating `--out`.
- **Validate-before-upload gate**: `validate_output(<out>)` runs automatically before uploading; any finding aborts the upload before contacting Hugging Face Hub.
- **Model card**: if `<out>/README.md` does not already exist, a portable MLX model card (source name, preset/quantization overrides, method, optional speculator, and `mlx_lm` / `mlx_vlm` usage — no host paths, timestamps, or tokens) is written before upload.
- **Token resolution & redaction**: `--hf-token` takes precedence over `HF_TOKEN`, then `HUGGING_FACE_HUB_TOKEN`, then local `huggingface_hub` cached login. The resolved token is also passed to `snapshot_download` for gated remote `--source` and `--speculator` repos, and is never printed, logged, or written into any output file.

#### Source Directory Requirements

- Architecture gate: supports both VLM (`architectures: ["Qwen3_5ForConditionalGeneration"]`, `model_type: "qwen3_5"`, `text_config.model_type: "qwen3_5_text"`, `vision_config.model_type` in `["qwen3_5_vision", "qwen3_5"]`) and text-only checkpoints (`architectures: ["Qwen3_5ForCausalLM"]`, `model_type` in `["qwen3_5_text", "qwen3_5"]`). Unrelated architectures are refused before writing output.
- `model.safetensors.index.json` (plus all referenced shards) or single-file `model.safetensors`.
- Optional `SHA256SUMS`: if present, all source shards are verified before conversion; mismatches abort without writing shards.
- Required runtime files copied to `--out`: `config.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json`, plus `chat_template.jinja`, `preprocessor_config.json`, `video_preprocessor_config.json` (all 7 required for VLM; vision preprocessors optional for text-only).

For `qwen3_5` checkpoints declaring `mtp_num_hidden_layers > 0`, native `mtp.*` head weights are retained and quantized automatically when no `--speculator` or `--bundle-drafter` is supplied (so models without a DFlash2 drafter can use built-in MTP self-speculation). Passing `--speculator`, `--bundle-drafter`, `--hadamard`, or `--no-mtp` excludes `mtp.*` before manifest pattern matching. Remaining keys must match exactly one rule in the manifest (`fnmatchcase`); source shards holding only excluded keys produce no output shard.

### `validate`

Verify the layout, quantization shapes, MLX `config.json` agreement, optional `speculator/` bundle, and index invariants of a converted output directory:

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
├── model-00001-of-0000N-<suffix>.safetensors  # -q4g64, -q6g64, -q8g64, or -mixed-g64
├── ...
├── index.json                                 # metadata (with quantization.overrides when mixed), weight_map, padding_map
├── profile.json                               # architecture, layer split, load transforms, inventory, optional speculator
├── config.json                                # includes MLX "quantization" block matching index.json
├── generation_config.json
├── tokenizer.json
├── tokenizer_config.json
├── chat_template.jinja                        # required for VLM; copied when present for text-only
├── preprocessor_config.json                   # VLM
├── video_preprocessor_config.json             # VLM
└── speculator/                                # optional DFlash2 drafter when --speculator is passed
    ├── config.json
    └── model.safetensors
```

Quantized modules are emitted as `.weight` (`U32`, packed little-endian 4/6/8-bit), `.scales` (`BF16`), and `.biases` (`BF16`) tensors matching `mlx.core.dequantize`. Preserved tensors (such as `model.visual.*`, norms, `A_log`, `dt_bias`, `conv1d.weight`, and any `:bf16` overrides) are stored verbatim. Every real tensor and shard data region starts on a 64-byte boundary.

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
