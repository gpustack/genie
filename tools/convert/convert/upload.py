"""Hugging Face Hub model card generation, post-validation upload, and collection registration.

Uploads a converted output directory to Hugging Face Hub via lazy
`huggingface_hub.HfApi` after verifying `validate_output(out_dir)` returns
zero findings, and optionally registers the uploaded model repository into a
Hugging Face collection (`--upload-collection <owner/slug>`).

Token resolution precedence:
1. explicit `--hf-token`
2. `HF_TOKEN` environment variable
3. `HUGGING_FACE_HUB_TOKEN` environment variable
4. `None` (falls back to local `huggingface_hub` cached login)

Raw tokens are never printed, logged, or written to any output file.
"""

from __future__ import annotations

import importlib
import json
import os
import re
from pathlib import Path

from .models import (
    JOINT_HEAD_CONFIG_NAME,
    JOINT_HEAD_WEIGHTS_NAME,
    QWEN3_5,
    QWEN4,
    ConfigError,
    resolve_model_adapter,
    resolve_model_adapter_by_type,
)
from .validate import validate_output

HF_TOKEN_ENV_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")
MODEL_CARD_NAME = "README.md"
_GIB = 1024 ** 3
_HF_TOKEN_RE = re.compile(r"hf_[A-Za-z0-9]{16,}")
_AUTO_TITLE_RE = re.compile(r"^# .+ \(MLX [0-9]+-bit(?: dynamic)?\)$", re.MULTILINE)
_MLX_REPO_SUFFIX_RE = re.compile(r"-mlx(?:-.*)?$", re.IGNORECASE)


def _clef_model_id_sample(repo_id: str | None, source_label: str) -> str:
    """Derive a concise SystemOne sample model ID from `repo_id` or `source_label`."""
    raw = Path(repo_id).name if repo_id else Path(source_label).name
    stem = _MLX_REPO_SUFFIX_RE.sub("", raw).strip("-_ ")
    if not stem:
        stem = raw.strip()
    return stem.lower() if stem else "decision-model"


class UploadError(Exception):
    """A converted output could not be validated or uploaded to Hugging Face Hub."""


def _is_valid_segment(segment: str) -> bool:
    if not segment or segment in (".", ".."):
        return False
    return all(ch.isalnum() or ch in "._-" for ch in segment)


def validate_repo_id(repo_id: str) -> str:
    """Validate a Hugging Face model repository ID (`owner/name`).

    Fails fast before any conversion work begins when the shape is invalid.
    """
    if not isinstance(repo_id, str):
        raise UploadError(
            f"invalid Hugging Face repo ID {repo_id!r}; expected 'owner/name'"
        )
    cleaned = repo_id.strip()
    if not cleaned or any(ch.isspace() for ch in cleaned):
        raise UploadError(
            f"invalid Hugging Face repo ID '{repo_id}'; expected 'owner/name'"
        )
    path = Path(cleaned)
    if path.is_absolute() or cleaned.startswith(".") or cleaned.startswith("~"):
        raise UploadError(
            f"invalid Hugging Face repo ID '{repo_id}'; expected 'owner/name'"
        )
    if "\\" in cleaned or cleaned.count(os.sep) != 1 or cleaned.endswith(os.sep):
        raise UploadError(
            f"invalid Hugging Face repo ID '{repo_id}'; expected 'owner/name'"
        )
    parts = path.parts
    if len(parts) != 2 or not all(_is_valid_segment(part) for part in parts):
        raise UploadError(
            f"invalid Hugging Face repo ID '{repo_id}'; expected 'owner/name'"
        )
    return cleaned


def validate_collection_slug(collection_slug: str) -> str:
    """Validate a Hugging Face collection slug (`owner/collection-slug`).

    Fails fast before any conversion or upload begins when malformed.
    """
    if not isinstance(collection_slug, str):
        raise UploadError(
            f"invalid Hugging Face collection slug {collection_slug!r}; "
            "expected 'owner/collection-slug'"
        )
    cleaned = collection_slug.strip()
    if not cleaned or any(ch.isspace() for ch in cleaned):
        raise UploadError(
            f"invalid Hugging Face collection slug '{collection_slug}'; "
            "expected 'owner/collection-slug'"
        )
    path = Path(cleaned)
    if path.is_absolute() or cleaned.startswith(".") or cleaned.startswith("~"):
        raise UploadError(
            f"invalid Hugging Face collection slug '{collection_slug}'; "
            "expected 'owner/collection-slug'"
        )
    if "\\" in cleaned or cleaned.count(os.sep) != 1 or cleaned.endswith(os.sep):
        raise UploadError(
            f"invalid Hugging Face collection slug '{collection_slug}'; "
            "expected 'owner/collection-slug'"
        )
    parts = path.parts
    if len(parts) != 2 or not all(_is_valid_segment(part) for part in parts):
        raise UploadError(
            f"invalid Hugging Face collection slug '{collection_slug}'; "
            "expected 'owner/collection-slug'"
        )
    return cleaned


def resolve_hf_token(explicit_token: str | None = None) -> str | None:
    """Resolve an HF token from explicit arg > HF_TOKEN > HUGGING_FACE_HUB_TOKEN."""
    if isinstance(explicit_token, str) and explicit_token.strip():
        return explicit_token.strip()
    for env_name in HF_TOKEN_ENV_VARS:
        value = os.environ.get(env_name, "").strip()
        if value:
            return value
    return None


def redact_token(message: str, token: str | None = None) -> str:
    """Ensure raw secret tokens never appear in any error or log string."""
    redacted = message
    if token and token in redacted:
        redacted = redacted.replace(token, "[REDACTED]")
    return _HF_TOKEN_RE.sub("[REDACTED]", redacted)


def default_commit_message(
    *,
    preset: str | None,
    bits: int,
    group_size: int,
    method: str,
    is_mixed: bool,
) -> str:
    """Build a concise default Hugging Face upload commit message."""
    if preset:
        precision = preset
    elif is_mixed:
        precision = f"mixed-g{group_size}"
    else:
        precision = f"q{bits}g{group_size}"
    return f"Upload Genie {precision} ({method.upper()}) checkpoint"


def _looks_like_repo_label(label: str) -> bool:
    try:
        validate_repo_id(label)
        return True
    except UploadError:
        return False


def extract_source_license(source_dir: Path | str | None) -> tuple[str | None, str | None]:
    """Read `(license, license_link)` from an upstream model directory's README.md YAML frontmatter."""
    if source_dir is None:
        return (None, None)
    readme = Path(source_dir) / MODEL_CARD_NAME
    if not readme.is_file():
        return (None, None)
    try:
        text = readme.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return (None, None)
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return (None, None)
    license_id: str | None = None
    license_link: str | None = None
    for line in lines[1:]:
        stripped = line.strip()
        if stripped == "---":
            break
        if stripped.startswith("license:") and license_id is None:
            val = stripped.split(":", 1)[1].strip().strip("\"'")
            if val:
                license_id = val
        elif stripped.startswith("license_link:") and license_link is None:
            val = stripped.split(":", 1)[1].strip().strip("\"'")
            if val:
                license_link = val
    return (license_id, license_link)


def _format_license(license_id: str | None, license_link: str | None) -> str:
    if license_id and license_link:
        return f"[{license_id}]({license_link})"
    if license_id:
        return f"`{license_id}`"
    return "See upstream model repository"


def _format_weight_size(total_size: int | None) -> str | None:
    if not isinstance(total_size, int) or total_size <= 0:
        return None
    if total_size >= _GIB:
        return f"~{total_size / _GIB:.2f} GiB weights"
    mib = total_size / (1024 ** 2)
    if mib >= 1.0:
        return f"~{mib:.2f} MiB weights"
    return f"{total_size} bytes weights"


def _summarize_override_modules(module_bases: list[str]) -> str:
    """Summarize module base names in a precision tier into concise prose."""
    leaves: list[str] = []
    seen: set[str] = set()
    for base in sorted(module_bases):
        leaf = base.rsplit(".", 1)[-1]
        if leaf.isdigit():
            parent = base.rsplit(".", 2)[-2] if base.count(".") >= 2 else base
            leaf = f"{parent}.*"
        if leaf not in seen:
            seen.add(leaf)
            leaves.append(leaf)
    if len(leaves) <= 6:
        return ", ".join(f"`{leaf}`" for leaf in leaves)
    shown = ", ".join(f"`{leaf}`" for leaf in leaves[:6])
    return f"{shown}, and {len(leaves) - 6} more module types"


def _preserved_description(model_type: str | None, is_vlm: bool) -> str:
    adapter = resolve_model_adapter_by_type(model_type) or QWEN3_5
    parts: list[str] = []
    if is_vlm:
        parts.append("`vision_tower.*` / vision encoder")
    parts.append("norms")
    parts.extend(adapter.card_preserved_items)
    return ", ".join(parts)


def render_model_card(
    *,
    source_label: str,
    quantization: dict,
    method: str,
    preset: str | None = None,
    preserve_sensitive: str | None = None,
    speculator: dict | None = None,
    repo_id: str | None = None,
    source_license: str | None = None,
    source_license_link: str | None = None,
    speculator_license: str | None = None,
    speculator_license_link: str | None = None,
    model_type: str | None = None,
    is_vlm: bool = False,
    total_size: int | None = None,
    shard_count: int | None = None,
    is_decision: bool = False,
    joint_head_size: int | None = None,
) -> str:
    """Render an Inkling2-aligned portable HF README.md model card.

    Emits zero host paths, zero timestamps, and zero tokens.
    """
    mode = quantization.get("mode", "affine")
    bits = quantization.get("bits", 4)
    group_size = quantization.get("group_size", 64)
    overrides = quantization.get("overrides") or {}
    is_mixed = isinstance(overrides, dict) and bool(overrides)
    is_dynamic = is_mixed or (isinstance(preset, str) and preset.endswith("-dynamic"))
    effective_decision = is_decision or (
        isinstance(joint_head_size, int) and joint_head_size > 0
    )
    has_jh_size = isinstance(joint_head_size, int) and joint_head_size > 0
    if isinstance(total_size, int) and total_size > 0:
        effective_total_size: int | None = total_size + (
            joint_head_size if has_jh_size else 0
        )
    elif has_jh_size:
        effective_total_size = joint_head_size
    else:
        effective_total_size = total_size

    source_is_repo = _looks_like_repo_label(source_label)
    spec_source = speculator.get("source") if isinstance(speculator, dict) else None
    spec_is_repo = isinstance(spec_source, str) and _looks_like_repo_label(spec_source)
    spec_path = (
        speculator.get("path", "speculator")
        if isinstance(speculator, dict)
        else "speculator"
    )

    adapter = resolve_model_adapter_by_type(model_type) or QWEN3_5
    is_asr = adapter.model_type == "cohere_asr_v2"
    if is_asr:
        pipeline_tag = "automatic-speech-recognition"
    elif is_vlm:
        pipeline_tag = "image-text-to-text"
    else:
        pipeline_tag = "text-generation"
    tags: list[str] = ["gpustack", "genie", "mlx"]
    if adapter.include_mlx_framework_tag and not effective_decision:
        tags.append("mlx-vlm" if is_vlm else "mlx-lm")
    if model_type:
        tags.append(model_type)
    tags.append("quantized")
    if is_mixed:
        tags.append("mixed-precision")
    if is_dynamic:
        tags.append("dynamic-quantization")
    tags.append(f"{bits}-bit")
    if isinstance(speculator, dict):
        tags.append("dflash2")
    if is_vlm:
        tags.append("multimodal")
    if is_asr:
        tags.extend(("asr", "speech-recognition"))
    if effective_decision:
        tags.extend(("decision-model", "systemone"))

    frontmatter: list[str] = ["---", "library_name: mlx"]
    if source_license:
        frontmatter.append(f"license: {source_license}")
    if source_license_link:
        frontmatter.append(f"license_link: {source_license_link}")
    frontmatter.append(f"pipeline_tag: {pipeline_tag}")

    base_models: list[str] = []
    if source_is_repo:
        base_models.append(source_label)
    if spec_is_repo and spec_source not in base_models:
        base_models.append(spec_source)
    if base_models:
        frontmatter.append("base_model:")
        for bm in base_models:
            frontmatter.append(f"  - {bm}")
        frontmatter.append("base_model_relation: quantized")

    frontmatter.append("tags:")
    for tag in tags:
        frontmatter.append(f"  - {tag}")
    frontmatter.append("---")

    source_url = f"https://huggingface.co/{source_label}" if source_is_repo else None
    source_display = f"[{source_label}]({source_url})" if source_url else f"`{source_label}`"
    spec_display = (
        f"[{spec_source}](https://huggingface.co/{spec_source})"
        if spec_is_repo
        else (f"`{spec_source}`" if spec_source else "`bundled`")
    )
    target_license_display = _format_license(source_license, source_license_link)
    spec_license_display = _format_license(
        speculator_license or source_license,
        speculator_license_link or (source_license_link if not speculator_license else None),
    )

    quant_label = f"{bits}-bit dynamic" if is_dynamic else f"{bits}-bit"
    arch_clause = f" (`{model_type}`)" if model_type else ""
    spec_path_slash = spec_path + chr(47)
    intro_extras: list[str] = []
    if is_vlm:
        intro_extras.append("preserving the full BF16 vision tower")
    if effective_decision:
        intro_extras.append(f"preserving `{JOINT_HEAD_WEIGHTS_NAME}` verbatim in BF16")
    if isinstance(speculator, dict):
        intro_extras.append(f"bundling {spec_display} under `{spec_path_slash}`")
    extras_text = f", {' and '.join(intro_extras)}" if intro_extras else ""

    title = repo_id or f"{source_label} (MLX {quant_label})"
    model_kind_desc = (
        "non-autoregressive SystemOne decision quantization"
        if effective_decision
        else "quantization"
    )
    lines: list[str] = [
        "\n".join(frontmatter),
        "",
        f"# {title}",
        "",
        f"An MLX-native {'mixed-precision ' if is_mixed else ''}{mode} (`group_size = {group_size}`) "
        f"{quant_label} {model_kind_desc} of {source_display}{arch_clause} for Apple Silicon, "
        f"recommended for use with [Genie](https://github.com/gpustack/genie){extras_text}.",
        "",
        "## Original Models & License",
        "",
        "| Role | Original Model | Original License |",
        "| --- | --- | --- |",
        f"| Target Model | {source_display} | {target_license_display} |",
    ]
    if isinstance(speculator, dict):
        lines.append(
            f"| Speculative Drafter (`{spec_path_slash}`) | {spec_display} | {spec_license_display} |"
        )

    detail_parts: list[str] = [f"`{quant_label}`"]
    if preset:
        detail_parts.append(f"preset `{preset}`")
    if preserve_sensitive:
        detail_parts.append(f"preserve-sensitive `{preserve_sensitive}`")
    size_str = _format_weight_size(effective_total_size)
    if size_str:
        detail_parts.append(size_str)
    if isinstance(shard_count, int) and shard_count > 0:
        detail_parts.append(f"{shard_count} Shard{'s' if shard_count != 1 else ''}")

    jh_note = (
        f" Backbone weights are quantized while `{JOINT_HEAD_WEIGHTS_NAME}` is preserved verbatim in BF16"
        if effective_decision
        else ""
    )
    lines.extend(
        [
            "",
            f"## Quantization Details ({', '.join(detail_parts)})",
            "",
            f"All quantized tensors use standard MLX `{mode}` packing (`group_size = {group_size}`, "
            f"method `{method}`) in 64-byte header-aligned safetensors with zero virtual padding keys"
            f"{' and per-module precision overrides in `config.json`' if is_mixed else ''}.{jh_note}",
            "",
            "| Precision | Modules | Override Count |",
            "| --- | --- | ---: |",
        ]
    )

    if is_mixed:
        bf16_overrides: list[str] = []
        mxfp4_overrides: list[str] = []
        by_bits: dict[int, list[str]] = {}
        for module_base, spec in sorted(overrides.items()):
            if spec is False:
                bf16_overrides.append(module_base)
            elif isinstance(spec, dict) and spec.get("mode") == "mxfp4":
                mxfp4_overrides.append(module_base)
            elif isinstance(spec, dict) and isinstance(spec.get("bits"), int):
                by_bits.setdefault(spec["bits"], []).append(module_base)
        if bf16_overrides:
            lines.append(
                f"| **BF16 (unquantized)** | {_summarize_override_modules(bf16_overrides)} | `{len(bf16_overrides)}` |"
            )
        if mxfp4_overrides:
            lines.append(
                f"| **4-bit OCP MXFP4 (`G32`, lossless)** | {_summarize_override_modules(mxfp4_overrides)} | `{len(mxfp4_overrides)}` |"
            )
        for ov_bits in sorted(by_bits, reverse=True):
            mod_list = by_bits[ov_bits]
            lines.append(
                f"| **{ov_bits}-bit (`Q{ov_bits}G{group_size}`)** | "
                f"{_summarize_override_modules(mod_list)} | `{len(mod_list)}` |"
            )

    lines.append(
        f"| **{bits}-bit (`Q{bits}G{group_size}`)** | Remaining quantized projections | base |"
    )
    lines.append(
        f"| **BF16 (preserved)** | {_preserved_description(model_type, is_vlm)} | preserved |"
    )
    if effective_decision:
        jh_size_label = _format_weight_size(joint_head_size)
        jh_desc = (
            f"`{JOINT_HEAD_WEIGHTS_NAME}` (`JointSchemaHead`, {jh_size_label})"
            if jh_size_label
            else f"`{JOINT_HEAD_WEIGHTS_NAME}` (`JointSchemaHead`)"
        )
        lines.append(f"| **BF16 (decision head)** | {jh_desc} | preserved |")
    if isinstance(speculator, dict):
        lines.append(
            f"| **Speculator (`{spec_path_slash}`)** | Bundled {spec_display} drafter | — |"
        )

    model_flag = f"--model-hf {repo_id}" if repo_id else "--model <model-dir>"
    auto_spec_note = (
        f" and automatically loads the bundled `{spec_path_slash}` drafter"
        if isinstance(speculator, dict)
        else ""
    )
    if effective_decision:
        cache_tracks = "4-track" if adapter is QWEN4 else "3-track"
        usage_intro = (
            "We recommend running this checkpoint with [Genie](https://github.com/gpustack/genie), "
            "a single-binary Apple Silicon inference engine with hardware-routed Metal / Metal 4 "
            f"kernels, automatic UMA context sizing, coherent {cache_tracks} prefix caching, and native "
            "`POST /v1/systemone` decision inference."
        )
        model_id_sample = _clef_model_id_sample(repo_id, source_label)
        invocation_section = [
            "### Decision Inference (`POST /v1/systemone`)",
            "",
            "```sh",
            "curl -fsS http://127.0.0.1:8000/v1/systemone \\",
            '  -H "Content-Type: application/json" \\',
            "  -d '{",
            f'    "model": "{model_id_sample}",',
            '    "state": {"status": "ok"},',
            '    "questions": {',
            '      "is_ready": {"type": "noul", "instructions": "Is the state ready?"}',
            "    }",
            "  }'",
            "```",
            "",
        ]
    elif is_asr:
        usage_intro = (
            "We recommend running this checkpoint with [Genie](https://github.com/gpustack/genie), "
            "a single-binary Apple Silicon speech recognition engine with hardware-routed "
            "Metal / Metal 4 kernels, pure-Rust audio ingress, word-level timestamps, "
            "and OpenAI-compatible `POST /v1/audio/transcriptions` plus encoder-only "
            "`POST /v1/audio/alignments` endpoints."
        )
        asr_model_id = (Path(repo_id).name if repo_id else Path(source_label).name) or "cohere-transcribe-2.0"
        invocation_section = [
            "### Transcribe (One-Shot)",
            "",
            "```sh",
            f"genie transcribe {model_flag} sample.wav --timestamps word",
            "```",
            "",
            "### Transcribe (`POST /v1/audio/transcriptions`)",
            "",
            "```sh",
            "curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \\",
            f'  -F "model={asr_model_id}" \\',
            '  -F "file=@sample.wav" \\',
            '  -F "response_format=verbose_json" \\',
            '  -F "timestamp_granularities[]=word"',
            "```",
            "",
        ]
    else:
        usage_intro = (
            "We recommend running this checkpoint with [Genie](https://github.com/gpustack/genie), "
            "a single-binary Apple Silicon LLM inference engine with hardware-routed Metal / Metal 4 "
            f"kernels, automatic UMA context sizing, zero-copy radix prefix caching{auto_spec_note}."
        )
        invocation_section = [
            "### Generate (One-Shot)",
            "",
            "```sh",
            "genie generate \\",
            f"  {model_flag} \\",
            '  --prompt "Write a Python Fibonacci function."',
            "```",
            "",
        ]

    lines.extend(
        [
            "",
            "## Usage (Recommended: Genie)",
            "",
            usage_intro,
            "",
            "### Install Genie",
            "",
            "Requires an Apple Silicon Mac (macOS 14.0+ compatible, macOS 26.0+ recommended) and Node.js 18+:",
            "",
            "```sh",
            "npm install -g --ignore-scripts @gpustack/genie",
            "# or: pnpm add -g --ignore-scripts @gpustack/genie",
            "```",
            "",
            "### Serve (Foreground)",
            "",
            "```sh",
            f"genie serve {model_flag}",
            "```",
            "",
            "### Start (Background)",
            "",
            "```sh",
            f"genie start {model_flag}",
            "genie ps       # status, PID, endpoint, and log path",
            "genie logs -f  # stream logs",
            "genie stop     # stop the service",
            "```",
            "",
            *invocation_section,
        ]
    )
    return "\n".join(lines)


def ensure_model_card(
    out_dir: Path | str,
    *,
    source_label: str,
    quantization: dict,
    method: str,
    preset: str | None = None,
    preserve_sensitive: str | None = None,
    speculator: dict | None = None,
    repo_id: str | None = None,
    source_license: str | None = None,
    source_license_link: str | None = None,
    speculator_license: str | None = None,
    speculator_license_link: str | None = None,
    model_type: str | None = None,
    is_vlm: bool = False,
    total_size: int | None = None,
    shard_count: int | None = None,
    is_decision: bool | None = None,
    joint_head_size: int | None = None,
) -> bool:
    """Write `<out_dir>/README.md` if absent. Returns True if created."""
    out = Path(out_dir)
    readme = out / MODEL_CARD_NAME
    if readme.exists():
        return False
    jh_weights = out / JOINT_HEAD_WEIGHTS_NAME
    resolved_is_decision = (
        is_decision
        if is_decision is not None
        else ((out / JOINT_HEAD_CONFIG_NAME).is_file() or jh_weights.is_file())
    )
    resolved_jh_size = (
        joint_head_size
        if joint_head_size is not None
        else (jh_weights.stat().st_size if jh_weights.is_file() else None)
    )
    body = render_model_card(
        source_label=source_label,
        quantization=quantization,
        method=method,
        preset=preset,
        preserve_sensitive=preserve_sensitive,
        speculator=speculator,
        repo_id=repo_id,
        source_license=source_license,
        source_license_link=source_license_link,
        speculator_license=speculator_license,
        speculator_license_link=speculator_license_link,
        model_type=model_type,
        is_vlm=is_vlm,
        total_size=total_size,
        shard_count=shard_count,
        is_decision=resolved_is_decision,
        joint_head_size=resolved_jh_size,
    )
    readme.write_text(body, encoding="utf-8")
    return True


def _prepare_model_card_for_upload(out: Path, repo_id: str) -> None:
    """Ensure `<out>/README.md` exists and specializes placeholder CLI flags to `repo_id`."""
    readme = out / MODEL_CARD_NAME
    if readme.is_file():
        text = readme.read_text(encoding="utf-8")
        if "--model <model-dir>" in text:
            updated = text.replace("--model <model-dir>", f"--model-hf {repo_id}")
            updated = _AUTO_TITLE_RE.sub(f"# {repo_id}", updated, count=1)
            if updated != text:
                readme.write_text(updated, encoding="utf-8")
        return

    index_path = out / "index.json"
    profile_path = out / "profile.json"
    config_path = out / "config.json"

    def _load_optional_json(path: Path):
        if not path.is_file():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise UploadError(f"{path.name} is unreadable: {exc}") from None

    index_doc = _load_optional_json(index_path)
    profile_doc = _load_optional_json(profile_path)
    config_doc = _load_optional_json(config_path)
    raw_meta = index_doc.get("metadata", {}) if isinstance(index_doc, dict) else {}
    meta = raw_meta if isinstance(raw_meta, dict) else {}
    quant = meta.get("quantization") if isinstance(meta.get("quantization"), dict) else {}
    source_shards = meta.get("source_shards")
    shard_count = len(source_shards) if isinstance(source_shards, dict) else None
    method = (
        profile_doc.get("method")
        if isinstance(profile_doc, dict) and isinstance(profile_doc.get("method"), str) and profile_doc.get("method")
        else "rtn"
    )
    preserve_sensitive = (
        profile_doc.get("preserve_sensitive")
        if isinstance(profile_doc, dict)
        else None
    )
    if preserve_sensitive is None:
        preserve_sensitive = meta.get("preserve_sensitive")
    adapter = None
    if isinstance(config_doc, dict):
        try:
            adapter = resolve_model_adapter(config_doc)
        except ConfigError:
            adapter = None
    recorded_source = (
        profile_doc.get("source_repo").strip()
        if isinstance(profile_doc, dict)
        and isinstance(profile_doc.get("source_repo"), str)
        and profile_doc.get("source_repo").strip()
        else None
    )
    fallback_source = recorded_source if recorded_source is not None else out.name
    fallback_license = (
        adapter.default_license
        if adapter is not None and adapter.default_license is not None
        else None
    )
    ensure_model_card(
        out,
        source_label=fallback_source,
        quantization=quant,
        method=method,
        preserve_sensitive=preserve_sensitive,
        speculator=(
            profile_doc.get("speculator") or profile_doc.get("drafter")
            if isinstance(profile_doc, dict)
            else None
        ),
        repo_id=repo_id,
        source_license=fallback_license,
        model_type=(
            config_doc.get("model_type") if isinstance(config_doc, dict) else None
        ),
        is_vlm=isinstance(config_doc.get("vision_config"), dict)
        if isinstance(config_doc, dict)
        else False,
        total_size=meta.get("total_size") if isinstance(meta, dict) else None,
        shard_count=shard_count,
    )


def upload_model_dir(
    out_dir: Path | str,
    repo_id: str,
    *,
    token: str | None = None,
    private: bool = False,
    commit_message: str | None = None,
    collection_slug: str | None = None,
) -> dict:
    """Validate `out_dir`, upload it to HF Hub via lazy `HfApi`, and optionally register in a collection.

    Refuses to upload if `validate_output(out_dir)` returns any finding.
    Never returns or logs the resolved token.
    """
    validated_repo = validate_repo_id(repo_id)
    validated_collection = (
        validate_collection_slug(collection_slug)
        if collection_slug is not None
        else None
    )
    out = Path(out_dir)
    if not out.is_dir():
        raise UploadError(f"output directory does not exist: {out}")

    findings = validate_output(out)
    if findings:
        preview = "; ".join(str(f) for f in findings[:5])
        suffix = f" (+{len(findings) - 5} more)" if len(findings) > 5 else ""
        raise UploadError(
            f"upload refused: output failed validation with {len(findings)} "
            f"finding(s): {preview}{suffix}"
        )

    try:
        hf_hub = importlib.import_module("huggingface_hub")
    except ImportError as exc:
        raise UploadError(
            f"uploading to Hugging Face Hub requires 'huggingface_hub' ({exc}). "
            "Install with: pip install huggingface-hub"
        ) from None

    resolved_token = resolve_hf_token(token)
    msg = (commit_message or "").strip() or "Upload Genie quantized checkpoint"
    _prepare_model_card_for_upload(out, validated_repo)

    try:
        api = hf_hub.HfApi(token=resolved_token)
        api.create_repo(
            repo_id=validated_repo,
            repo_type="model",
            exist_ok=True,
            private=bool(private),
        )
        upload_resp = api.upload_folder(
            folder_path=str(out),
            repo_id=validated_repo,
            repo_type="model",
            commit_message=msg,
        )
        if validated_collection is not None:
            api.add_collection_item(
                collection_slug=validated_collection,
                item_id=validated_repo,
                item_type="model",
                exists_ok=True,
            )
    except Exception as exc:  # noqa: BLE001
        detail = redact_token(str(exc), resolved_token)
        raise UploadError(
            f"failed to upload '{validated_repo}' to Hugging Face Hub: {detail}"
        ) from None

    result: dict = {
        "repo_id": validated_repo,
        "private": bool(private),
        "commit_message": msg,
    }
    if validated_collection is not None:
        result["collection_slug"] = validated_collection
    commit_url = getattr(upload_resp, "commit_url", None)
    if isinstance(commit_url, str) and commit_url:
        result["commit_url"] = redact_token(commit_url, resolved_token)
    elif isinstance(upload_resp, str) and upload_resp:
        result["commit_url"] = redact_token(upload_resp, resolved_token)
    return result
