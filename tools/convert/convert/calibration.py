"""Calibration dataset management with on-demand download and local caching.

Named open-source calibration presets:
- `tulu3`: `allenai/tulu-3-sft-mixture` (streaming chat/instruction mixture)
- `bartowski-v3`: `lemon07r/pile-calibration-v3` (with raw text fallback)
- `pile-val`: `mit-han-lab/pile-val-backup`
- `neuralmagic`: `neuralmagic/calibration`

Also accepts local `.txt` / `.jsonl` files and `hf:<org/dataset>` specs.

Cache layout under `<cache_dir>` (default `$GENIE_CONVERT_CACHE/calibration`
or `~/.cache/genie-convert/calibration`):
- `<key>-n<samples>.jsonl`      (one JSON object `{"text": "..."}` per line)
- `<key>-n<samples>.meta.json`  (`source`, `preset`, `samples`, `sha256`)

When a cached `.jsonl` exists, is non-empty, and matches `.meta.json`'s
SHA-256 (when `.meta.json` exists), it is reused immediately with zero
network requests. Downloads are written atomically via temp file + `os.replace`.

Third-party libraries (`datasets`) are imported lazily only on cache miss
for remote Hugging Face datasets; local files and cache hits use Python
stdlib only.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from urllib import error as urllib_error
from urllib import request as urllib_request

CACHE_ENV_VAR = "GENIE_CONVERT_CACHE"

# Raw text fallback for `bartowski-v3` when Hugging Face `datasets` is unavailable.
BARTOWSKI_V3_FALLBACK_URL = (
    "https://gist.githubusercontent.com/bartowski1182/"
    "eb213dccb3571f863da82e99418f81e8/raw/"
    "2c64bb691316d32915b188e495754ef34931ae71/calibration_datav3.txt"
)


@dataclass(frozen=True)
class CalibrationPresetSpec:
    """Metadata describing one built-in calibration dataset preset."""

    name: str
    hf_repo: str
    splits: tuple[str, ...]
    fallback_url: str | None = None


CALIBRATION_PRESETS: dict[str, CalibrationPresetSpec] = {
    "tulu3": CalibrationPresetSpec(
        name="tulu3",
        hf_repo="allenai/tulu-3-sft-mixture",
        splits=("train",),
    ),
    "bartowski-v3": CalibrationPresetSpec(
        name="bartowski-v3",
        hf_repo="lemon07r/pile-calibration-v3",
        splits=("train", "validation"),
        fallback_url=BARTOWSKI_V3_FALLBACK_URL,
    ),
    "pile-val": CalibrationPresetSpec(
        name="pile-val",
        hf_repo="mit-han-lab/pile-val-backup",
        splits=("validation", "train"),
    ),
    "neuralmagic": CalibrationPresetSpec(
        name="neuralmagic",
        hf_repo="neuralmagic/calibration",
        splits=("LLM", "train"),
    ),
}


class CalibrationError(Exception):
    """A calibration dataset could not be resolved, loaded, or cached."""


@dataclass(frozen=True)
class CalibrationDataset:
    """Loaded calibration texts and cache provenance."""

    samples: tuple[str, ...]
    source: str
    preset: str | None
    cache_path: Path | None
    sha256: str
    from_cache: bool


def default_calibration_cache_dir() -> Path:
    """Return `$GENIE_CONVERT_CACHE/calibration` or `~/.cache/genie-convert/calibration`."""
    env_dir = os.environ.get(CACHE_ENV_VAR, "").strip()
    if env_dir:
        return Path(env_dir).expanduser() / "calibration"
    return Path.home() / ".cache" / "genie-convert" / "calibration"


def _sanitize_cache_key(name: str) -> str:
    cleaned = [
        ch if (ch.isalnum() or ch in "._-") else "-"
        for ch in name
    ]
    result = "".join(cleaned).strip("-")
    if not result:
        raise CalibrationError(f"cannot derive a cache key from '{name}'")
    return result


def _cache_paths(cache_dir: Path, key: str, samples: int) -> tuple[Path, Path]:
    stem = f"{_sanitize_cache_key(key)}-n{samples}"
    return cache_dir / f"{stem}.jsonl", cache_dir / f"{stem}.meta.json"


def _sha256_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def render_record_text(record: object) -> str:
    """Render one dataset row (dict or string) into clean calibration text."""
    if isinstance(record, str):
        return record.strip()
    if not isinstance(record, dict):
        return ""

    messages = record.get("messages") or record.get("conversations")
    if isinstance(messages, list) and messages:
        parts: list[str] = []
        for turn in messages:
            if not isinstance(turn, dict):
                continue
            role = str(turn.get("role") or turn.get("from") or "user").strip()
            content = turn.get("content") or turn.get("value") or ""
            if isinstance(content, list):
                content = "\n".join(
                    str(item.get("text", ""))
                    for item in content
                    if isinstance(item, dict) and item.get("text")
                )
            text = str(content).strip()
            if text:
                parts.append(f"{role}: {text}")
        if parts:
            return "\n".join(parts)

    for field in ("text", "content", "input", "prompt"):
        val = record.get(field)
        if isinstance(val, str) and val.strip():
            completion = record.get("completion") or record.get("output") or ""
            if field == "prompt" and isinstance(completion, str) and completion.strip():
                return f"{val.strip()}\n{completion.strip()}"
            return val.strip()

    return ""


def _split_plain_text(raw: str, max_samples: int, chunk_chars: int = 4096) -> list[str]:
    """Split a plain `.txt` corpus into up to `max_samples` clean chunks."""
    paragraphs = [p.strip() for p in raw.split("\n\n") if p.strip()]
    if len(paragraphs) >= max_samples:
        return paragraphs[:max_samples]
    if len(paragraphs) >= max(2, max_samples // 4):
        return paragraphs[:max_samples]

    # Fall back to fixed character chunks when the file has few paragraph breaks.
    text = raw.strip()
    if not text:
        return []
    chunks = [
        text[i : i + chunk_chars].strip()
        for i in range(0, len(text), chunk_chars)
    ]
    return [chunk for chunk in chunks if chunk][:max_samples]


def _read_jsonl_samples(raw_bytes: bytes, max_samples: int) -> list[str]:
    samples: list[str] = []
    for line_no, raw_line in enumerate(raw_bytes.decode("utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CalibrationError(
                f"invalid JSON on line {line_no}: {exc}"
            ) from None
        rendered = render_record_text(obj)
        if rendered:
            samples.append(rendered)
            if len(samples) >= max_samples:
                break
    return samples


def _load_local_file(path: Path, max_samples: int) -> CalibrationDataset:
    if not path.is_file():
        raise CalibrationError(f"calibration file does not exist: {path}")
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise CalibrationError(f"cannot read calibration file '{path}': {exc}") from None
    if not raw.strip():
        raise CalibrationError(f"calibration file is empty: {path}")

    digest = _sha256_bytes(raw)
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        samples = _read_jsonl_samples(raw, max_samples)
    elif suffix == ".json":
        try:
            doc = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CalibrationError(f"invalid calibration JSON '{path}': {exc}") from None
        if isinstance(doc, list):
            samples = [
                text
                for item in doc
                if (text := render_record_text(item))
            ][:max_samples]
        else:
            raise CalibrationError(
                f"calibration JSON '{path}' must hold a list of records"
            )
    else:
        try:
            decoded = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise CalibrationError(
                f"calibration file '{path}' is not valid UTF-8: {exc}"
            ) from None
        samples = _split_plain_text(decoded, max_samples)

    if not samples:
        raise CalibrationError(f"calibration file '{path}' yielded zero usable samples")

    return CalibrationDataset(
        samples=tuple(samples),
        source=path.name,
        preset=None,
        cache_path=path,
        sha256=digest,
        from_cache=True,
    )


def _fetch_hf_streaming(
    repo_id: str, splits: Sequence[str], max_samples: int
) -> list[str]:
    try:
        datasets = importlib.import_module("datasets")
    except ImportError as exc:
        raise CalibrationError(
            f"downloading calibration dataset '{repo_id}' requires the "
            f"'datasets' package ({exc}). Install with: pip install datasets"
        ) from None

    last_error: Exception | None = None
    for split in splits:
        try:
            stream = datasets.load_dataset(repo_id, split=split, streaming=True)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            continue
        samples: list[str] = []
        for row in stream:
            rendered = render_record_text(row)
            if rendered:
                samples.append(rendered)
                if len(samples) >= max_samples:
                    break
        if samples:
            return samples
    raise CalibrationError(
        f"failed to stream calibration samples from '{repo_id}' "
        f"(splits={list(splits)}): {last_error}"
    )


def _fetch_text_url(url: str, max_samples: int) -> list[str]:
    try:
        with urllib_request.urlopen(url, timeout=60) as response:
            raw = response.read().decode("utf-8")
    except (OSError, urllib_error.URLError, UnicodeDecodeError) as exc:
        raise CalibrationError(
            f"failed to download calibration text from '{url}': {exc}"
        ) from None
    samples = _split_plain_text(raw, max_samples)
    if not samples:
        raise CalibrationError(f"downloaded calibration text from '{url}' was empty")
    return samples


def _default_fetcher(
    repo_id: str,
    splits: Sequence[str],
    max_samples: int,
    fallback_url: str | None,
) -> tuple[list[str], str]:
    try:
        return _fetch_hf_streaming(repo_id, splits, max_samples), repo_id
    except CalibrationError:
        if fallback_url is None:
            raise
    return _fetch_text_url(fallback_url, max_samples), fallback_url


def _atomic_write_bytes(target: Path, payload: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    try:
        tmp.write_bytes(payload)
        os.replace(tmp, target)
    except OSError as exc:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise CalibrationError(f"cannot write cache file '{target}': {exc}") from None


def _try_load_cache(
    data_path: Path, meta_path: Path, max_samples: int
) -> tuple[list[str], str, str | None] | None:
    if not data_path.is_file():
        return None
    try:
        raw = data_path.read_bytes()
    except OSError:
        return None
    if not raw.strip():
        return None

    measured_sha = _sha256_bytes(raw)
    recorded_source: str | None = None
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        expected_sha = meta.get("sha256")
        if not isinstance(expected_sha, str) or expected_sha != measured_sha:
            return None
        source = meta.get("source")
        if isinstance(source, str) and source:
            recorded_source = source

    try:
        samples = _read_jsonl_samples(raw, max_samples)
    except CalibrationError:
        return None
    if not samples:
        return None
    return samples, measured_sha, recorded_source


def load_calibration_data(
    spec: str,
    *,
    samples: int = 256,
    cache_dir: Path | str | None = None,
    fetcher: Callable[[str, Sequence[str], int, str | None], tuple[list[str], str]]
    | None = None,
) -> CalibrationDataset:
    """Resolve and load calibration samples from a preset, local file, or `hf:<repo>`.

    Named presets and `hf:<org/dataset>` sources are cached under `cache_dir`
    as `<key>-n<samples>.jsonl` + `<key>-n<samples>.meta.json`. Valid cached
    files are reused immediately with zero network requests.
    """
    if isinstance(samples, bool) or not isinstance(samples, int) or samples <= 0:
        raise CalibrationError(
            f"calibration sample count must be a positive integer, got {samples!r}"
        )
    if not isinstance(spec, str) or not spec.strip():
        raise CalibrationError("calibration dataset spec must be a non-empty string")
    spec = spec.strip()

    # 1. Local file path (if it exists on disk or ends with a file extension).
    candidate_path = Path(spec).expanduser()
    if candidate_path.is_file():
        return _load_local_file(candidate_path, samples)
    if spec.endswith((".txt", ".jsonl", ".json")):
        raise CalibrationError(f"calibration file does not exist: {spec}")

    # 2. Named preset or `hf:<org/dataset>`.
    preset_name: str | None = None
    if spec in CALIBRATION_PRESETS:
        preset = CALIBRATION_PRESETS[spec]
        preset_name = preset.name
        cache_key = preset.name
        repo_id = preset.hf_repo
        splits: tuple[str, ...] = preset.splits
        fallback_url = preset.fallback_url
    elif spec.startswith("hf:"):
        repo_id = spec[3:].strip()
        if not repo_id:
            raise CalibrationError("empty Hugging Face dataset ID after 'hf:'")
        cache_key = f"hf-{repo_id}"
        splits = ("train", "validation")
        fallback_url = None
    else:
        known = ", ".join(sorted(CALIBRATION_PRESETS))
        raise CalibrationError(
            f"unknown calibration data '{spec}'; use a preset ({known}), "
            "a local .txt/.jsonl path, or 'hf:<org/dataset>'"
        )

    resolved_cache_dir = (
        Path(cache_dir).expanduser()
        if cache_dir is not None
        else default_calibration_cache_dir()
    )
    data_path, meta_path = _cache_paths(resolved_cache_dir, cache_key, samples)

    cached = _try_load_cache(data_path, meta_path, samples)
    if cached is not None:
        cached_samples, cached_sha, recorded_source = cached
        return CalibrationDataset(
            samples=tuple(cached_samples),
            source=recorded_source or repo_id,
            preset=preset_name,
            cache_path=data_path,
            sha256=cached_sha,
            from_cache=True,
        )

    fetch_fn = fetcher if fetcher is not None else _default_fetcher
    fetched_samples, actual_source = fetch_fn(repo_id, splits, samples, fallback_url)
    if not fetched_samples:
        raise CalibrationError(
            f"calibration source '{repo_id}' returned zero usable samples"
        )
    trimmed = [s for s in fetched_samples if isinstance(s, str) and s.strip()][:samples]
    if not trimmed:
        raise CalibrationError(
            f"calibration source '{repo_id}' yielded no non-empty text samples"
        )

    jsonl_bytes = (
        "\n".join(json.dumps({"text": text}, ensure_ascii=False) for text in trimmed)
        + "\n"
    ).encode("utf-8")
    digest = _sha256_bytes(jsonl_bytes)
    meta_doc = {
        "source": actual_source,
        "preset": preset_name or cache_key,
        "samples": len(trimmed),
        "sha256": digest,
    }
    meta_bytes = (json.dumps(meta_doc, indent=2, sort_keys=True) + "\n").encode("utf-8")

    _atomic_write_bytes(data_path, jsonl_bytes)
    _atomic_write_bytes(meta_path, meta_bytes)

    return CalibrationDataset(
        samples=tuple(trimmed),
        source=actual_source,
        preset=preset_name,
        cache_path=data_path,
        sha256=digest,
        from_cache=False,
    )
