"""Exclusion first, then exactly one class per key.

Classification order is fixed. Keys under the exclusion prefix are
removed before any manifest pattern runs, so no excluded key can be
absorbed into the preserved set by pattern order. Each remaining key is
then tested against the manifest, and a key in no class or in more than
one class is an error rather than a silent default.

Every expected failure is a returned error value. Nothing here reads a
tensor header, a tensor payload or a model directory.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .manifest import PRESERVED_CLASS, Manifest

# The exclusion set is explicit and machine-checkable: every key
# beginning with this prefix, and nothing else.
EXCLUDED_PREFIX = "mtp."

EXCLUDED = "excluded"
QUANTIZED = "quantized"
PRESERVED = "preserved"

KEYS_FIXTURE_PATH = (
    Path(__file__).resolve().parent.parent / "fixtures" / "keys-1199.json"
)


class ClassificationError(Exception):
    """A key could not be assigned exactly one class."""


class UnknownKeyError(ClassificationError):
    """A key matched no manifest class."""

    def __init__(self, key: str):
        super().__init__(f"key '{key}' belongs to no class")
        self.key = key


class AmbiguousKeyError(ClassificationError):
    """A key matched more than one manifest class."""

    def __init__(self, key: str, matches):
        self.key = key
        self.classes = tuple(match.class_name for match in matches)
        self.patterns = tuple(match.pattern for match in matches)
        rendered = ", ".join(
            f"'{match.pattern}' in class '{match.class_name}'" for match in matches
        )
        super().__init__(
            f"key '{key}' belongs to {len(matches)} classes: {rendered}"
        )


@dataclass(frozen=True)
class Classification:
    """The three disjoint classes covering a key list exactly once."""

    excluded: tuple[str, ...] = ()
    quantized: tuple[str, ...] = ()
    preserved: tuple[str, ...] = ()

    @property
    def total(self) -> int:
        return len(self.excluded) + len(self.quantized) + len(self.preserved)


def classify_key(key: str, manifest: Manifest, *, keep_mtp: bool = False) -> str:
    """Return the single class of `key`.

    The exclusion prefix is tested before any manifest pattern runs unless
    `keep_mtp=True` explicitly enables native `mtp.*` head classification.
    """
    if (not keep_mtp and key.startswith(EXCLUDED_PREFIX)) or manifest.is_excluded(key):
        return EXCLUDED

    matches = manifest.matches(key)
    if not matches:
        raise UnknownKeyError(key)
    if len(matches) > 1:
        raise AmbiguousKeyError(key, matches)

    if matches[0].class_name == PRESERVED_CLASS:
        return PRESERVED
    return QUANTIZED


def classify_keys(keys, manifest: Manifest, *, keep_mtp: bool = False) -> Classification:
    """Classify every key, and fail rather than assign a default."""
    excluded: list[str] = []
    quantized: list[str] = []
    preserved: list[str] = []

    for key in keys:
        bucket = classify_key(key, manifest, keep_mtp=keep_mtp)
        if bucket == EXCLUDED:
            excluded.append(key)
        elif bucket == QUANTIZED:
            quantized.append(key)
        else:
            preserved.append(key)

    return Classification(tuple(excluded), tuple(quantized), tuple(preserved))


def load_keys(path: Path | str = KEYS_FIXTURE_PATH) -> tuple[str, ...]:
    """Read the committed key list.

    The list is a committed fixture of complete key strings. This opens
    no model directory and reads no tensor header.
    """
    target = Path(path)
    try:
        document = json.loads(target.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ClassificationError(f"cannot read the key fixture: {exc}") from None
    except json.JSONDecodeError as exc:
        raise ClassificationError(f"{target.name} is not valid JSON: {exc}") from None

    if not isinstance(document, list) or not all(
        isinstance(key, str) and key for key in document
    ):
        raise ClassificationError(
            f"{target.name} must hold a list of non-empty strings"
        )
    if len(set(document)) != len(document):
        raise ClassificationError(f"{target.name} repeats a key")
    return tuple(document)
