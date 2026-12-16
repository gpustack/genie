"""CF-4 shard mapping, and the CF-4 and CF-6 output index document.

One included source file owns exactly one output file. The output name is
the source stem with a precision token appended before `.safetensors`:
- uniform 4-bit group 64: `-q4g64` (e.g. `model-00001-of-00002-q4g64.safetensors`)
- uniform 5/6/8-bit group 64: `-q5g64`, `-q6g64`, or `-q8g64`
- mixed precision group 64: `-mixed-g64`

Ownership follows the source file that held a tensor and nothing else:
no layer is kept whole, no file is merged, no tensor is re-boxed into a
new shard, and a tensor is never split across two outputs.

A source file whose every key is excluded owns no output at all. The
prediction file is therefore neither renamed nor converted, and this
module refuses a shard that emits nothing rather than writing an empty
third file.

`total_size` is the exact sum of the real emitted tensor bytes. It is
computed from the emitted byte lengths alone, so alignment padding cannot
enter it: padding is reported in its own per-file and total fields, and
adding padding changes those and leaves `total_size` untouched.

This module opens no file, reads no tensor payload and names no host
path. Expected failures are `IndexBuildError`; malformed input raises
nothing else.
"""

from __future__ import annotations

from dataclasses import dataclass

from .classify import Classification
from .layout import ALIGNMENT, PAD_PREFIX
from .manifest import Manifest

# CF-4: the output name is the source stem with the precision token
# appended, followed by the suffix. The token is appended, never
# substituted in place, and the suffix is never dropped.
PRECISION_SUFFIX = "-q4g64"
KNOWN_PRECISION_SUFFIXES = (
    "-q4g64",
    "-q5g64",
    "-q6g64",
    "-q8g64",
    "-mixed-g64",
)
SOURCE_SUFFIX = ".safetensors"


class IndexBuildError(Exception):
    """A shard set cannot be described by an index."""


@dataclass(frozen=True)
class ConverterIdentity:
    """The converter name and version the index records."""

    name: str
    version: str


@dataclass(frozen=True)
class EmittedTensor:
    """One real emitted tensor, by the bytes it actually occupies."""

    name: str
    nbytes: int
    source_key: str


@dataclass(frozen=True)
class ShardRecord:
    """One included source file and the output file it owns."""

    source: str
    source_sha256: str
    source_keys: tuple[str, ...]
    emitted: tuple[EmittedTensor, ...]
    pad_keys: tuple[str, ...] = ()
    pad_bytes: int = 0
    output_suffix: str = PRECISION_SUFFIX

    @property
    def output(self) -> str:
        return output_name(self.source, suffix=self.output_suffix)

    @property
    def real_bytes(self) -> int:
        return sum(tensor.nbytes for tensor in self.emitted)


def precision_suffix(bits: int, group_size: int, *, mixed: bool = False) -> str:
    """Return the shard filename precision token for a conversion run."""
    if mixed:
        return f"-mixed-g{group_size}"
    return f"-q{bits}g{group_size}"


def output_name(source: str, *, suffix: str = PRECISION_SUFFIX) -> str:
    """Return the output file name for one included source file.

    A name that already carries a precision token is refused, because
    appending it again would make two different sources claim one output.
    """
    if not isinstance(source, str) or not source:
        raise IndexBuildError("a source file name is not a non-empty string")
    tokens = {suffix, *KNOWN_PRECISION_SUFFIXES}
    for token in tokens:
        if token in source:
            raise IndexBuildError(
                f"source '{source}' already carries the precision token "
                f"'{token}'"
            )
    if not source.endswith(SOURCE_SUFFIX):
        raise IndexBuildError(
            f"source '{source}' is not a {SOURCE_SUFFIX} file"
        )
    stem = source[: -len(SOURCE_SUFFIX)]
    if not stem:
        raise IndexBuildError(f"source '{source}' has no stem")
    return f"{stem}{suffix}{SOURCE_SUFFIX}"


def build_index(
    shards: tuple[ShardRecord, ...],
    *,
    classification: Classification,
    manifest: Manifest,
    converter: ConverterIdentity,
    bits: int | None = None,
    group_size: int | None = None,
    overrides: dict[str, dict[str, int] | bool] | None = None,
    drafter: dict | None = None,
    preserve_sensitive: str | None = None,
) -> dict:
    """Return the index document covering every output file.

    The caller passes one record per included source file. Ownership is
    checked in both directions: every emitted tensor names a source key
    its own output owns, and every source key that is not excluded is
    emitted by exactly one output.

    `total_size` counts real emitted bytes only.
    """
    records = _checked_records(shards, classification=classification)

    weight_map: dict[str, str] = {}
    padding_map: dict[str, list[str]] = {}
    pad_bytes_by_output: dict[str, int] = {}
    real_bytes_by_output: dict[str, int] = {}
    source_shards: dict[str, dict] = {}

    for record in records:
        output = record.output
        for tensor in record.emitted:
            if tensor.name in weight_map:
                raise IndexBuildError(
                    f"emitted key '{tensor.name}' appears in both "
                    f"'{weight_map[tensor.name]}' and '{output}'"
                )
            weight_map[tensor.name] = output

        pad_bytes_by_output[output] = record.pad_bytes
        real_bytes_by_output[output] = record.real_bytes
        source_shards[output] = {
            "source": record.source,
            "source_sha256": record.source_sha256,
        }
        if record.pad_keys:
            padding_map[output] = list(record.pad_keys)

    for output, keys in padding_map.items():
        for key in keys:
            if key in weight_map:
                raise IndexBuildError(
                    f"padding key '{key}' of '{output}' is also a real "
                    "emitted key"
                )

    quantization_block: dict = {
        "mode": manifest.mode,
        "bits": manifest.bits if bits is None else bits,
        "group_size": manifest.group_size if group_size is None else group_size,
    }
    if overrides:
        quantization_block["overrides"] = dict(sorted(overrides.items()))

    metadata = {
        "total_size": sum(real_bytes_by_output.values()),
        "quantization": quantization_block,
        "converter": {"name": converter.name, "version": converter.version},
        "manifest_sha256": manifest.digest,
        "alignment": ALIGNMENT,
        "alignment_pad_prefix": PAD_PREFIX,
        "alignment_pad_bytes": dict(sorted(pad_bytes_by_output.items())),
        "alignment_pad_bytes_total": sum(pad_bytes_by_output.values()),
        "excluded_keys": [
            key for key in classification.excluded if key not in weight_map
        ],
        "source_shards": dict(sorted(source_shards.items())),
    }
    if drafter is not None:
        metadata["drafter"] = drafter
    if preserve_sensitive is not None:
        metadata["preserve_sensitive"] = preserve_sensitive
    return {
        "metadata": metadata,
        "weight_map": dict(sorted(weight_map.items())),
        "padding_map": dict(sorted(padding_map.items())),
    }


def build_safetensors_index(index_document: dict) -> dict:
    """Build standard Hugging Face / MLX `model.safetensors.index.json`.

    Contains only `metadata.total_size` and `weight_map` with zero
    virtual padding keys, matching `gpustack/Inkling-2-Mini-MLX-4bit-dynamic`
    and standard MLX/HF conventions.
    """
    metadata = index_document.get("metadata", {})
    weight_map = index_document.get("weight_map", {})
    return {
        "metadata": {"total_size": int(metadata["total_size"])},
        "weight_map": dict(sorted(weight_map.items())),
    }


def _checked_records(
    shards: tuple[ShardRecord, ...], *, classification: Classification
) -> tuple[ShardRecord, ...]:
    """Return the records unchanged, or refuse the shard set."""
    records = tuple(shards)
    if not records:
        raise IndexBuildError("an index needs at least one output file")

    seen_sources: dict[str, str] = {}
    seen_outputs: dict[str, str] = {}
    source_owner: dict[str, str] = {}

    for record in records:
        if not isinstance(record, ShardRecord):
            raise IndexBuildError(f"shard entry {record!r} is not a ShardRecord")

        output = record.output
        if record.source in seen_sources:
            raise IndexBuildError(
                f"source '{record.source}' is described more than once"
            )
        if output in seen_outputs:
            raise IndexBuildError(
                f"output '{output}' is claimed by both "
                f"'{seen_outputs[output]}' and '{record.source}'"
            )
        seen_sources[record.source] = output
        seen_outputs[output] = record.source

        if not isinstance(record.source_sha256, str) or not record.source_sha256:
            raise IndexBuildError(
                f"output '{output}' has no source content hash"
            )
        if not record.source_keys:
            raise IndexBuildError(
                f"source '{record.source}' records no source key"
            )
        if not record.emitted:
            raise IndexBuildError(
                f"source '{record.source}' emits no tensor, so it owns no "
                "output file"
            )

        for key in record.source_keys:
            if not isinstance(key, str) or not key:
                raise IndexBuildError(
                    f"source '{record.source}' records a key that is not a "
                    "non-empty string"
                )
            if key in source_owner:
                raise IndexBuildError(
                    f"source key '{key}' appears in both "
                    f"'{source_owner[key]}' and '{record.source}'"
                )
            source_owner[key] = record.source

        _check_emitted(record, output, classification=classification)
        _check_padding(record, output)

    return records


def _check_emitted(
    record: ShardRecord, output: str, *, classification: Classification
) -> None:
    """Check one shard's emitted tensors against its own source keys."""
    owned = set(record.source_keys)
    emitted_names: set[str] = set()
    covered: set[str] = set()

    for tensor in record.emitted:
        if not isinstance(tensor, EmittedTensor):
            raise IndexBuildError(
                f"output '{output}' holds {tensor!r}, which is not an "
                "EmittedTensor"
            )
        if not isinstance(tensor.name, str) or not tensor.name:
            raise IndexBuildError(
                f"output '{output}' holds a tensor with no name"
            )
        if tensor.name in emitted_names:
            raise IndexBuildError(
                f"output '{output}' emits '{tensor.name}' more than once"
            )
        emitted_names.add(tensor.name)

        if tensor.name.startswith(PAD_PREFIX):
            raise IndexBuildError(
                f"emitted key '{tensor.name}' carries the reserved padding "
                f"prefix '{PAD_PREFIX}'"
            )
        size = tensor.nbytes
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise IndexBuildError(
                f"emitted key '{tensor.name}' has byte count {size!r}, which "
                "is not a non-negative integer"
            )

        if tensor.source_key not in owned:
            raise IndexBuildError(
                f"emitted key '{tensor.name}' claims source key "
                f"'{tensor.source_key}', which output '{output}' does not own"
            )
        if tensor.source_key in classification.excluded:
            raise IndexBuildError(
                f"emitted key '{tensor.name}' comes from excluded source key "
                f"'{tensor.source_key}'"
            )
        covered.add(tensor.source_key)

    excluded_set = set(classification.excluded)
    dropped = sorted(
        key for key in owned if key not in covered and key not in excluded_set
    )
    if dropped:
        raise IndexBuildError(
            f"output '{output}' omits source key '{dropped[0]}', which its "
            "source file owns"
        )


def _check_padding(record: ShardRecord, output: str) -> None:
    """Check one shard's padding keys and figure against each other."""
    seen: set[str] = set()
    for key in record.pad_keys:
        if not isinstance(key, str) or not key:
            raise IndexBuildError(
                f"output '{output}' holds a padding key that is not a "
                "non-empty string"
            )
        if not key.startswith(PAD_PREFIX):
            raise IndexBuildError(
                f"padding key '{key}' does not carry the reserved prefix "
                f"'{PAD_PREFIX}'"
            )
        if key in seen:
            raise IndexBuildError(
                f"output '{output}' declares padding key '{key}' twice"
            )
        seen.add(key)

    size = record.pad_bytes
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise IndexBuildError(
            f"output '{output}' has padding byte count {size!r}, which is not "
            "a non-negative integer"
        )
    if size and not record.pad_keys:
        raise IndexBuildError(
            f"output '{output}' records {size} padding bytes and no padding "
            "key"
        )
