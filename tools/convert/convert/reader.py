"""Header-only reads and bounded payload reads of a safetensors file.

The reader exists so the conversion drive can stream one tensor at a
time instead of materializing a 50-gigabyte shard. It reads the header
through the same eight-byte little-endian length the format reserves,
and reads a payload by seeking to the range the header declares.

`read_payload_range` reads any declared span of one tensor, so a caller
may take a tensor a row block at a time and never hold the whole of it.
`iter_payload_chunks` walks a whole tensor in bounded chunks. Both
check every read they perform; neither trusts a declared span it did not
read, and neither reads past the end of the entry it was given.

Coordinates follow the format: a header `data_offsets` pair is relative
to the start of the data region, and the data region starts at eight
plus the header length. This module translates to absolute offsets and
checks every read it performs; it never trusts a declared span it did
not read.

Expected failures are `ReaderError`; malformed input raises nothing
else. The module imports the standard library only.
"""

from __future__ import annotations

import json
import struct
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

HEADER_LENGTH_BYTES = 8


class ReaderError(Exception):
    """A safetensors file could not be read as the format requires."""


@dataclass(frozen=True)
class HeaderEntry:
    """One real header entry, with the offsets already separated."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    relative_start: int
    relative_end: int
    nbytes: int


@dataclass(frozen=True)
class SourceHeader:
    """A parsed header, its length, and the absolute data start."""

    entries: tuple[HeaderEntry, ...]
    header_length: int

    @property
    def data_start(self) -> int:
        return HEADER_LENGTH_BYTES + self.header_length

    def entry(self, key: str) -> HeaderEntry:
        for entry in self.entries:
            if entry.name == key:
                return entry
        raise ReaderError(f"key '{key}' is absent from the header")

    @property
    def region_bytes(self) -> int:
        if not self.entries:
            return 0
        return max(entry.relative_end for entry in self.entries)


def read_header(path: Path | str) -> SourceHeader:
    """Read the eight-byte length and the header body of one file.

    No payload byte is read. The header must decode to a JSON object
    whose every value carries a string dtype, a list shape and a
    two-entry start/end pair with end not below start.
    """
    target = Path(path)
    with target.open("rb") as handle:
        raw_length = handle.read(HEADER_LENGTH_BYTES)
        if len(raw_length) != HEADER_LENGTH_BYTES:
            raise ReaderError(f"{target.name}: header length is truncated")
        (header_length,) = struct.unpack("<Q", raw_length)
        try:
            blob = handle.read(header_length)
        except OSError as exc:
            raise ReaderError(f"{target.name}: header body unreadable: {exc}") from None
    if len(blob) != header_length:
        raise ReaderError(f"{target.name}: header body is truncated")

    try:
        document = json.loads(blob.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ReaderError(f"{target.name}: header is not valid JSON: {exc}") from None
    if not isinstance(document, dict):
        raise ReaderError(f"{target.name}: header is not a JSON object")

    entries: list[HeaderEntry] = []
    for name, value in document.items():
        if name == "__metadata__":
            continue
        if not isinstance(value, dict):
            raise ReaderError(f"{target.name}: entry '{name}' is not an object")
        dtype = value.get("dtype")
        shape = value.get("shape")
        offsets = value.get("data_offsets")
        if not isinstance(dtype, str) or not dtype:
            raise ReaderError(f"{target.name}: entry '{name}' has no dtype")
        if not isinstance(shape, list) or not all(
            isinstance(dim, int) and not isinstance(dim, bool) and dim >= 0
            for dim in shape
        ):
            raise ReaderError(f"{target.name}: entry '{name}' has a bad shape")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(
                isinstance(off, int) and not isinstance(off, bool) for off in offsets
            )
            or offsets[1] < offsets[0]
        ):
            raise ReaderError(
                f"{target.name}: entry '{name}' has a bad data_offsets pair"
            )
        entries.append(
            HeaderEntry(
                name=name,
                dtype=dtype,
                shape=tuple(shape),
                relative_start=offsets[0],
                relative_end=offsets[1],
                nbytes=offsets[1] - offsets[0],
            )
        )

    return SourceHeader(entries=tuple(entries), header_length=header_length)


def read_payload(path: Path | str, header: SourceHeader, entry: HeaderEntry) -> bytearray:
    """Read exactly one tensor's declared byte range.

    The absolute range is `data_start + relative`. A short read, a read
    past the file, or a span the file cannot hold is a `ReaderError`
    rather than a shorter buffer. The buffer comes back as a bytearray
    so a multi-gigabyte tensor is never copied a second time on its way
    to the quantizer or the writer.

    A caller that does not need the whole tensor at once should use
    `read_payload_range` or `iter_payload_chunks` instead: this
    function's buffer is the size of the tensor, so its cost follows the
    tensor rather than the caller's memory budget.
    """
    return read_payload_range(path, header, entry, 0, entry.nbytes)


def read_payload_range(
    path: Path | str,
    header: SourceHeader,
    entry: HeaderEntry,
    relative_offset: int,
    nbytes: int,
) -> bytearray:
    """Read one bounded span from inside one tensor's declared range.

    `relative_offset` and `nbytes` are measured from the entry's own
    start, so a caller can take any slice of a tensor without holding
    the rest. The span is refused when it leaves the entry, which is
    what stops a caller from reading a neighbour's bytes by arithmetic
    error, and a short read is a `ReaderError` rather than a short
    buffer. The returned buffer is a bytearray, so the span is not
    copied again on its way to a caller.
    """
    if relative_offset < 0 or nbytes < 0:
        raise ReaderError(
            f"'{entry.name}' span starts at {relative_offset} for {nbytes} "
            "bytes, which is not a position inside the tensor"
        )
    if relative_offset + nbytes > entry.nbytes:
        raise ReaderError(
            f"'{entry.name}' holds {entry.nbytes} bytes, so a span of "
            f"{nbytes} bytes at offset {relative_offset} leaves the tensor"
        )

    target = Path(path)
    buffer = bytearray(nbytes)
    if nbytes == 0:
        return buffer
    with target.open("rb") as handle:
        handle.seek(header.data_start + entry.relative_start + relative_offset)
        read = handle.readinto(buffer)
    if read is None or read != nbytes:
        raise ReaderError(
            f"{target.name}: '{entry.name}' short read at offset "
            f"{relative_offset}, {read} of {nbytes} bytes"
        )
    return buffer


def iter_payload_chunks(
    path: Path | str, header: SourceHeader, entry: HeaderEntry, *, chunk_bytes: int
) -> Iterator[bytearray]:
    """Walk one tensor's bytes in chunks of at most `chunk_bytes`.

    The chunks tile the entry in order with no gap and no repeat, and
    the last one carries whatever is left, so concatenating them returns
    the tensor's bytes exactly. Only one chunk is alive at a time, which
    is what makes a preserved tensor's copy cost follow the chunk rather
    than the tensor.
    """
    if chunk_bytes <= 0:
        raise ReaderError(f"chunk size {chunk_bytes} is not a positive byte count")
    offset = 0
    while offset < entry.nbytes:
        span = min(chunk_bytes, entry.nbytes - offset)
        yield read_payload_range(path, header, entry, offset, span)
        offset += span
