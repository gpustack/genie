"""DFlash2 speculator bundling into `<out>/speculator/`.

Bundles a local speculator directory or Hugging Face repo (`org/model`,
resolved lazily via `huggingface_hub.snapshot_download`) into
`<out>/speculator/` so `genie serve --model <out>` auto-discovers the
drafter out of the box.

Validates that the source holds a valid `config.json` and at least one
non-empty `.safetensors` file before writing anything into `<out>`.
Records portable metadata (no host paths) for `profile.json`.
"""

from __future__ import annotations

import importlib
import json
import shutil
from pathlib import Path

SPECULATOR_SUBDIR = "speculator"
DRAFTER_SUBDIR = "dflash2"

# Top-level file suffixes bundled when copying a speculator checkpoint.
_ALLOWED_SUFFIXES = (".safetensors", ".json", ".jinja", ".txt", ".model")


class SpeculatorError(Exception):
    """A speculator directory or repository could not be bundled."""


def _looks_like_hf_repo(spec: str) -> bool:
    path = Path(spec)
    if path.is_absolute() or spec.startswith(".") or spec.startswith("~"):
        return False
    parts = path.parts
    return len(parts) == 2 and all(bool(p) for p in parts)


def resolve_speculator_source(
    spec: Path | str, *, token: str | None = None
) -> tuple[Path, str]:
    """Resolve a local speculator directory or HF repo ID.

    Returns `(local_directory, portable_source_label)` where the label
    carries no absolute host path (either the repo ID or directory basename).
    """
    if isinstance(spec, Path):
        if not spec.is_dir():
            raise SpeculatorError(f"speculator directory is missing: {spec}")
        return spec, spec.name

    if not isinstance(spec, str) or not spec.strip():
        raise SpeculatorError("speculator path must be a non-empty string")
    spec = spec.strip()

    candidate = Path(spec).expanduser()
    if candidate.is_dir():
        return candidate, candidate.name

    if _looks_like_hf_repo(spec):
        try:
            hf_hub = importlib.import_module("huggingface_hub")
        except ImportError as exc:
            raise SpeculatorError(
                f"downloading remote speculator '{spec}' requires "
                f"'huggingface_hub' ({exc}). Install with: pip install huggingface-hub"
            ) from None
        try:
            if token is not None:
                downloaded = hf_hub.snapshot_download(repo_id=spec, token=token)
            else:
                downloaded = hf_hub.snapshot_download(repo_id=spec)
        except Exception as exc:  # noqa: BLE001
            detail = str(exc)
            if token and token in detail:
                detail = detail.replace(token, "[REDACTED]")
            raise SpeculatorError(
                f"failed to download speculator '{spec}': {detail}"
            ) from None
        return Path(downloaded), spec

    raise SpeculatorError(f"speculator directory is missing: {spec}")


def validate_speculator_dir(directory: Path) -> tuple[dict, tuple[Path, ...]]:
    """Validate that `directory` holds a valid `config.json` and `.safetensors`."""
    if not directory.is_dir():
        raise SpeculatorError(f"speculator directory is missing: {directory}")

    config_path = directory / "config.json"
    if not config_path.is_file():
        raise SpeculatorError(
            f"speculator directory '{directory.name}' is missing config.json"
        )
    try:
        config_doc = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SpeculatorError(
            f"speculator config.json is not valid JSON: {exc}"
        ) from None
    if not isinstance(config_doc, dict):
        raise SpeculatorError("speculator config.json is not a JSON object")

    safetensors = tuple(
        sorted(
            p
            for p in directory.iterdir()
            if p.is_file() and p.name.endswith(".safetensors")
        )
    )
    if not safetensors:
        raise SpeculatorError(
            f"speculator directory '{directory.name}' contains no .safetensors file"
        )
    for weight_file in safetensors:
        if weight_file.stat().st_size == 0:
            raise SpeculatorError(
                f"speculator weight file '{weight_file.name}' is empty"
            )
    return config_doc, safetensors


def _bundle_into_subdir(
    source: Path | str, out_dir: Path | str, *, subdir: str
) -> dict:
    """Copy a validated speculator/drafter into `<out_dir>/<subdir>/` and return metadata."""
    source_dir, source_label = resolve_speculator_source(source)
    config_doc, safetensors = validate_speculator_dir(source_dir)

    target_dir = Path(out_dir) / subdir
    if target_dir.exists() and any(target_dir.iterdir()):
        raise SpeculatorError(
            f"speculator destination already exists and is not empty: {target_dir}"
        )
    target_dir.mkdir(parents=True, exist_ok=True)

    copied_files: list[str] = []
    total_bytes = 0
    for item in sorted(source_dir.iterdir(), key=lambda p: p.name):
        if not item.is_file() or item.name.startswith("."):
            continue
        if not item.name.endswith(_ALLOWED_SUFFIXES):
            continue
        dest = target_dir / item.name
        shutil.copyfile(item, dest)
        copied_files.append(item.name)
        total_bytes += dest.stat().st_size

    meta: dict = {
        "path": subdir,
        "source": source_label,
        "files": copied_files,
        "safetensors_files": [p.name for p in safetensors],
        "total_bytes": total_bytes,
    }
    if isinstance(config_doc.get("model_type"), str):
        meta["model_type"] = config_doc["model_type"]
    if isinstance(config_doc.get("architectures"), list):
        meta["architectures"] = list(config_doc["architectures"])
    return meta


def bundle_speculator(source: Path | str, out_dir: Path | str) -> dict:
    """Copy a validated speculator into `<out_dir>/speculator/` and return metadata."""
    return _bundle_into_subdir(source, out_dir, subdir=SPECULATOR_SUBDIR)


def bundle_drafter(
    source: Path | str, out_dir: Path | str, *, subdir: str = DRAFTER_SUBDIR
) -> dict:
    """Copy a validated DFlash2 drafter into `<out_dir>/dflash2/` and return metadata."""
    return _bundle_into_subdir(source, out_dir, subdir=subdir)
