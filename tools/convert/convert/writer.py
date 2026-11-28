"""One output shard per source shard, written with the CF-6 layout.

The writer reads a source shard with the installed standard reader, keeps
every real tensor's name, dtype, shape and bytes exactly as read, and
writes one output file holding the layout `layout.py` planned. It does not
merge source shards, does not re-box a tensor, and does not quantize: the
quantized form is the work of the spike task, and the manifest only says
which keys take part.

Every padding run is a header entry. The data region is therefore tiled
exactly once, and a reader that reports every key reports the padding keys
alongside the real ones. Consumers filter by the reserved prefix after
checking that an entry really is padding.

Output order is the ascending key order of the source shard, so the layout
is a deterministic function of the source key set rather than of any
ordering choice. Padding sequence numbers are per file and follow that
order.

The output carries no timestamp, host name, user name, absolute source
path or run identifier. Expected failures are `WriteError` and its
subclasses; malformed input raises nothing else.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .layout import (
    HEADER_LENGTH_BYTES,
    PAD_PREFIX,
    LayoutError,
    LayoutEntry,
    ShardLayout,
    TensorSpec,
    check_layout,
    plan_layout,
)

# The package imports the standard library only. The installed standard
# reader is supplied by the caller through `reader`, so importing this
# module never loads a native runtime. T2's light-lane isolation test
# asserts exactly that, and the writer holds to the same rule.


class WriteError(Exception):
    """A shard could not be written from the source it was given."""


class ReservedPrefixError(WriteError):
    """A source name would collide with the reserved padding prefix."""


class SourceReadError(WriteError):
    """The source shard could not be read as a safetensors file."""


@dataclass(frozen=True)
class SourceTensor:
    """One real tensor exactly as the standard reader returned it."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    payload: bytes


@dataclass(frozen=True)
class ShardWrite:
    """What one written shard contains, for the caller and the tests.

    `layout` is the planned layout the bytes follow, so the caller never
    re-derives offsets from the file it just wrote.
    """

    destination: Path
    layout: ShardLayout
    real_keys: tuple[str, ...]
    padding_keys: tuple[str, ...]
    file_size: int

    @property
    def real_bytes(self) -> int:
        return self.layout.real_bytes

    @property
    def alignment_bytes(self) -> int:
        return self.layout.alignment_bytes


def read_source_shard(source: Path | str, reader) -> tuple[SourceTensor, ...]:
    """Read one source shard through a reader the caller supplies.

    `reader` is any callable taking a path and yielding
    `(name, dtype, shape, payload)` tuples. In the converter it is the
    installed standard reader on the numpy framework and the CPU.

    Tensors come back in ascending name order, so the caller gets the
    same sequence on every run and from every reader. Names, dtypes,
    shapes and bytes are the reader's own values and are never recomputed
    from one another, so a reader disagreement cannot pass silently.
    """
    path = Path(source)
    try:
        listed = tuple((key, *rest) for key, *rest in reader(path))
    except Exception as exc:
        raise SourceReadError(f"cannot read source shard {path.name}: {exc}") from None

    tensors = []
    for key, dtype, shape, payload in sorted(listed, key=lambda item: item[0]):
        tensors.append(
            SourceTensor(
                name=key,
                dtype=dtype,
                shape=tuple(shape),
                payload=bytes(payload),
            )
        )
    return tuple(tensors)


def write_shard(
    source: Path | str,
    destination: Path | str,
    tensors=None,
    reader=None,
) -> ShardWrite:
    """Write one output shard from one source shard.

    `tensors` defaults to what `reader` returns from `source`, so a
    caller passes either a reader or a tensor set, never neither.
    Passing tensors explicitly is how a caller supplies a set the reader
    cannot produce, and it is the seam the fixture builders use.

    A source tensor name carrying the reserved prefix is rejected before
    a byte is written, so padding can never shadow a real weight.
    """
    if tensors is None:
        if reader is None:
            raise WriteError(
                "write_shard needs either a tensor set or a reader"
            )
        entries = read_source_shard(source, reader)
    else:
        entries = tuple(tensors)
    if not entries:
        raise WriteError(f"source shard {Path(source).name} holds no tensor")

    for tensor in entries:
        if tensor.name.startswith(PAD_PREFIX):
            raise ReservedPrefixError(
                f"source tensor '{tensor.name}' carries the reserved padding "
                f"prefix '{PAD_PREFIX}'"
            )

    specs = tuple(
        TensorSpec(
            name=tensor.name,
            dtype=tensor.dtype,
            shape=tensor.shape,
            nbytes=len(tensor.payload),
        )
        for tensor in entries
    )

    try:
        layout = plan_layout(specs)
        check_layout(layout)
    except LayoutError as exc:
        raise WriteError(f"cannot lay out the source shard: {exc}") from None

    payloads = {tensor.name: tensor.payload for tensor in entries}
    _write_bytes(Path(destination), encode_shard(layout, payloads))

    return ShardWrite(
        destination=Path(destination),
        layout=layout,
        real_keys=tuple(entry.name for entry in layout.real_entries),
        padding_keys=tuple(entry.name for entry in layout.padding_entries),
        file_size=layout.file_size,
    )


def encode_shard(layout: ShardLayout, payloads: dict[str, bytes]) -> bytes:
    """Return the whole file bytes for a planned layout.

    Padding bytes are zeros. A missing payload for a real tensor is a
    `WriteError` rather than a silent hole, because a hole is exactly
    what the CF-6 rules forbid.
    """
    data = bytearray()
    for entry in layout.entries:
        if entry.is_padding:
            data.extend(bytes(entry.nbytes))
            continue
        payload = payloads.get(entry.name)
        if payload is None:
            raise WriteError(
                f"no payload for real tensor '{entry.name}'"
            )
        if len(payload) != entry.nbytes:
            raise WriteError(
                f"real tensor '{entry.name}' has {len(payload)} bytes, but "
                f"its layout entry declares {entry.nbytes}"
            )
        data.extend(payload)
    return (
        len(layout.header_bytes).to_bytes(HEADER_LENGTH_BYTES, "little")
        + layout.header_bytes
        + bytes(data)
    )


def _write_bytes(destination: Path, blob: bytes) -> None:
    """Write the whole file in one call, so no partial shard is left."""
    destination.write_bytes(blob)


def entry_nbytes(entry: LayoutEntry) -> int:
    """Bytes an entry occupies. Padding length included."""
    return entry.nbytes


def header_length_of(blob: bytes) -> int:
    """Header length from a file's first eight bytes.

    The fixture builders in the tests need to read back a file they just
    wrote in order to violate it. This reads the length field only and
    never decodes tensor payload, so it stays in the fixture lane.
    """
    if len(blob) < HEADER_LENGTH_BYTES:
        raise WriteError("a shard is shorter than its own header length")
    return int.from_bytes(blob[:HEADER_LENGTH_BYTES], "little")
