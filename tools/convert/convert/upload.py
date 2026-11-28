"""Hugging Face Hub model card generation and post-validation upload.

Uploads a converted output directory to Hugging Face Hub via lazy
`huggingface_hub.HfApi` after verifying `validate_output(out_dir)` returns
zero findings.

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
from pathlib import Path

from .validate import validate_output

HF_TOKEN_ENV_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")
MODEL_CARD_NAME = "README.md"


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


def resolve_hf_token(explicit_token: str | None = None) -> str | None:
    """Resolve an HF token from explicit arg > HF_TOKEN > HUGGING_FACE_HUB_TOKEN."""
    if isinstance(explicit_token, str) and explicit_token.strip():
        return explicit_token.strip()
    for env_name in HF_TOKEN_ENV_VARS:
        value = os.environ.get(env_name, "").strip()
        if value:
            return value
    return None


def redact_token(message: str, token: str | None) -> str:
    """Ensure a raw secret token never appears in any error or log string."""
    if token and token in message:
        return message.replace(token, "[REDACTED]")
    return message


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


def render_model_card(
    *,
    source_label: str,
    quantization: dict,
    method: str,
    preset: str | None = None,
    speculator: dict | None = None,
    repo_id: str | None = None,
    source_license: str | None = None,
    source_license_link: str | None = None,
) -> str:
    """Render a portable Hugging Face README.md model card (no host paths/timestamps/tokens)."""
    mode = quantization.get("mode", "affine")
    bits = quantization.get("bits", 4)
    group_size = quantization.get("group_size", 64)
    overrides = quantization.get("overrides") or {}

    frontmatter = ["---", "library_name: mlx"]
    if source_license:
        frontmatter.append(f"license: {source_license}")
    if source_license_link:
        frontmatter.append(f"license_link: {source_license_link}")
    frontmatter.extend(["tags:", "- gpustack", "- mlx", "- quantized"])
    source_is_repo = _looks_like_repo_label(source_label)
    if source_is_repo:
        frontmatter.append(f"base_model: {source_label}")
        frontmatter.append("base_model_relation: quantized")
    frontmatter.append("---")

    source_url = f"https://huggingface.co/{source_label}" if source_is_repo else None
    source_display = f"[{source_label}]({source_url})" if source_url else f"`{source_label}`"
    if source_license and source_license_link:
        license_display = f"[{source_license}]({source_license_link})"
    elif source_license:
        license_display = f"`{source_license}`"
    else:
        license_display = "See upstream model repository"

    title = repo_id or f"{source_label} (MLX Quantized)"
    lines: list[str] = [
        "\n".join(frontmatter),
        "",
        f"# {title}",
        "",
        "Mixed-precision affine (`group_size = 64`) MLX checkpoint for Apple Silicon (`mlx-lm` / `mlx-vlm`).",
        "",
        "## Original Model & License",
        "",
        f"- **Original model**: {source_display}",
        f"- **Original license**: {license_display}",
        "",
        "## Conversion Details",
        "",
        f"- **Source**: {source_display}",
        f"- **Method**: `{method}`",
        f"- **Quantization**: `{mode}`, default `{bits}-bit`, `group_size = {group_size}`",
    ]
    if preset:
        lines.append(f"- **Preset**: `{preset}`")

    if isinstance(overrides, dict) and overrides:
        counts: dict[str, int] = {}
        for spec in overrides.values():
            if spec is False:
                label = "BF16"
            elif isinstance(spec, dict) and "bits" in spec:
                label = f"Q{spec['bits']}G{spec.get('group_size', group_size)}"
            else:
                label = "custom"
            counts[label] = counts.get(label, 0) + 1
        breakdown = ", ".join(f"{label}: {count}" for label, count in sorted(counts.items()))
        lines.append(
            f"- **Mixed-precision overrides**: {len(overrides)} module(s) ({breakdown})"
        )

    if isinstance(speculator, dict):
        spec_source = speculator.get("source", "bundled")
        spec_path = speculator.get("path", "speculator")
        spec_display = (
            f"[{spec_source}](https://huggingface.co/{spec_source})"
            if isinstance(spec_source, str) and _looks_like_repo_label(spec_source)
            else f"`{spec_source}`"
        )
        lines.append(
            f"- **Speculator**: bundled at `{spec_path}` (source: {spec_display})"
        )

    model_ref = repo_id or "<model-dir>"
    lines.extend(
        [
            "",
            "## Usage with MLX",
            "",
            "```sh",
            f"python -m mlx_lm generate --model {model_ref} --prompt \"Write a quick bash script.\"",
            "",
            f"# Multimodal (mlx-vlm)",
            f"python -m mlx_vlm generate --model {model_ref} --prompt \"Describe this image.\" --image <path>",
            "```",
            "",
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
    speculator: dict | None = None,
    repo_id: str | None = None,
    source_license: str | None = None,
    source_license_link: str | None = None,
) -> bool:
    """Write `<out_dir>/README.md` if absent. Returns True if created."""
    readme = Path(out_dir) / MODEL_CARD_NAME
    if readme.exists():
        return False
    body = render_model_card(
        source_label=source_label,
        quantization=quantization,
        method=method,
        preset=preset,
        speculator=speculator,
        repo_id=repo_id,
        source_license=source_license,
        source_license_link=source_license_link,
    )
    readme.write_text(body, encoding="utf-8")
    return True


def upload_model_dir(
    out_dir: Path | str,
    repo_id: str,
    *,
    token: str | None = None,
    private: bool = False,
    commit_message: str | None = None,
) -> dict:
    """Validate `out_dir` and upload it to Hugging Face Hub via lazy `HfApi`.

    Refuses to upload if `validate_output(out_dir)` returns any finding.
    Never returns or logs the resolved token.
    """
    validated_repo = validate_repo_id(repo_id)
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
    commit_url = getattr(upload_resp, "commit_url", None)
    if isinstance(commit_url, str) and commit_url:
        result["commit_url"] = redact_token(commit_url, resolved_token)
    elif isinstance(upload_resp, str) and upload_resp:
        result["commit_url"] = redact_token(upload_resp, resolved_token)
    return result
