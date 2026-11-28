"""CF-6 layout arithmetic for one output shard.

Every real tensor starts on a 64-byte boundary, and every byte of the
data region is indexed by a header entry. Both hold at once only because
the alignment padding is itself an indexed 8-bit entry.

Two coordinates are kept apart on purpose. A header `data_offsets` pair is
relative to the start of the data region, while the alignment rule is
about the absolute file offset. `data_start` is a multiple of 64, so the
two are congruent modulo 64 and the padding arithmetic can run entirely
in relative coordinates. The absolute end of an entry and the end of the
data region are different quantities and are never one variable.

Header padding carries spaces only, and only far enough to align the data
start. It never absorbs a tensor-region alignment, because the padding
arithmetic never consults the header length.

This module does arithmetic and header serialization only. It opens no
file, reads no tensor payload and names no host path. Expected failures
are `LayoutError`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

# CF-6. Every real tensor starts on a 64-byte boundary, with no
# exemption, and the data region starts on the same boundary.
ALIGNMENT = 64

# CF-6. The prefix is fixed and reserved. It is written only by the
# converter, and a source name carrying it is rejected rather than
# shadowed.
PAD_PREFIX = "__genie_align_"

# The sequence is per file and zero padded, so padding keys sort in
# layout order and a reader can name the one that failed a check.
PAD_SEQUENCE_WIDTH = 6

# CF-6. Padding is 8-bit unsigned integer with one dimension.
PAD_DTYPE = "U8"

# A safetensors file opens with the header length as eight little-endian
# bytes, so the header occupies the same eight bytes the format reserves.
HEADER_LENGTH_BYTES = 8

# Header padding is spaces only. These bytes are header whitespace, not
# data-region bytes.
HEADER_PAD_BYTE = 0x20


class LayoutError(Exception):
    """A tensor set cannot be laid out under the CF-6 rules."""


@dataclass(frozen=True)
class TensorSpec:
    """One real tensor as the layout needs it, before any byte is read.

    `nbytes` is the stored byte count. CF-6 computes it from the dtype
    and the shape, so a caller that disagrees with either is rejected
    rather than laid out.
    """

    name: str
    dtype: str
    shape: tuple[int, ...]
    nbytes: int


@dataclass(frozen=True)
class LayoutEntry:
    """One header entry, real or padding, in relative coordinates."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    nbytes: int
    relative_start: int
    is_padding: bool

    @property
    def relative_end(self) -> int:
        return self.relative_start + self.nbytes

    def header_value(self) -> dict:
        return {
            "dtype": self.dtype,
            "shape": list(self.shape),
            "data_offsets": [self.relative_start, self.relative_end],
        }


@dataclass(frozen=True)
class ShardLayout:
    """A complete header and the order its entries occupy the region.

    `header_bytes` already carries its own trailing spaces, so
    `data_start` is `HEADER_LENGTH_BYTES + len(header_bytes)` and needs
    no second pass.
    """

    header_bytes: bytes
    entries: tuple[LayoutEntry, ...]

    @property
    def data_start(self) -> int:
        return HEADER_LENGTH_BYTES + len(self.header_bytes)

    @property
    def real_entries(self) -> tuple[LayoutEntry, ...]:
        return tuple(entry for entry in self.entries if not entry.is_padding)

    @property
    def padding_entries(self) -> tuple[LayoutEntry, ...]:
        return tuple(entry for entry in self.entries if entry.is_padding)

    @property
    def real_bytes(self) -> int:
        return sum(entry.nbytes for entry in self.real_entries)

    @property
    def alignment_bytes(self) -> int:
        return sum(entry.nbytes for entry in self.padding_entries)

    @property
    def region_bytes(self) -> int:
        """Bytes the data region holds. Equal to the largest relative end."""
        if not self.entries:
            return 0
        return max(entry.relative_end for entry in self.entries)

    @property
    def file_size(self) -> int:
        """Absolute end of the last entry, and of the file."""
        return self.data_start + self.region_bytes

    def absolute_start(self, entry: LayoutEntry) -> int:
        return self.data_start + entry.relative_start

    def absolute_end(self, entry: LayoutEntry) -> int:
        return self.data_start + entry.relative_end

    def padding_name(self, sequence: int) -> str:
        return f"{PAD_PREFIX}{sequence:0{PAD_SEQUENCE_WIDTH}d}"


def plan_layout(tensors: Sequence[TensorSpec]) -> ShardLayout:
    """Lay out real tensors in order and return the whole shard header.

    One policy, with no tail exception: a real tensor whose byte count
    does not reach the next boundary is followed by exactly one indexed
    padding entry, including when it is the last tensor of the file.
    Each output file is padded independently, so the saving a tail
    exception could offer is deliberately not taken.

    Every expected failure is a `LayoutError` naming the offending
    tensor. Malformed input raises nothing else.
    """
    checked = tuple(_validate(spec, index) for index, spec in enumerate(tensors))
    _reject_duplicates(checked)

    entries: list[LayoutEntry] = []
    offset = 0
    padding_sequence = 0

    for spec in checked:
        entries.append(
            LayoutEntry(
                name=spec.name,
                dtype=spec.dtype,
                shape=spec.shape,
                nbytes=spec.nbytes,
                relative_start=offset,
                is_padding=False,
            )
        )
        offset += spec.nbytes

        # The gap follows the tensor, not the next one. Emitting it here
        # is what gives the last tensor of a file its padding entry
        # instead of a truncated tail.
        gap = _padding_for(offset)
        if gap:
            entries.append(
                LayoutEntry(
                    name=f"{PAD_PREFIX}{padding_sequence:0{PAD_SEQUENCE_WIDTH}d}",
                    dtype=PAD_DTYPE,
                    shape=(gap,),
                    nbytes=gap,
                    relative_start=offset,
                    is_padding=True,
                )
            )
            padding_sequence += 1
            offset += gap

    return ShardLayout(
        header_bytes=serialize_header(entries), entries=tuple(entries)
    )


def serialize_header(entries: Sequence[LayoutEntry]) -> bytes:
    """Return the header JSON padded with spaces to a 64-aligned data start.

    Only spaces are added, and only to the end. The number of spaces
    depends on the header length alone, so it can never absorb a
    tensor-region alignment.
    """
    document = {entry.name: entry.header_value() for entry in entries}
    encoded = json.dumps(document, separators=(",", ":")).encode("utf-8")

    total = HEADER_LENGTH_BYTES + len(encoded)
    spaces = (-total) % ALIGNMENT
    return encoded + bytes([HEADER_PAD_BYTE]) * spaces


def padding_entry_lengths(tensors: Sequence[TensorSpec]) -> tuple[int, ...]:
    """Return the length of each padding run a tensor set produces.

    This is the same arithmetic `plan_layout` performs, exposed so a
    caller can check the padding budget without building a header. A
    tensor that needs no padding contributes no entry.
    """
    checked = tuple(_validate(spec, index) for index, spec in enumerate(tensors))
    _reject_duplicates(checked)

    lengths: list[int] = []
    offset = 0
    for spec in checked:
        offset += spec.nbytes
        gap = _padding_for(offset)
        if gap:
            lengths.append(gap)
            offset += gap
    return tuple(lengths)


def check_layout(layout: ShardLayout) -> None:
    """Check a planned layout against the CF-6 rules.

    This is the shape of the gate, applied to a layout this module built.
    The committed fixtures and the full pre-filter suite belong to the
    layout validator task; this covers the rules the writer relies on:
    the aligned data start, an aligned real start for every real tensor,
    contiguity with no overlap, an aligned padding end, and one padding
    entry per gap with no tail exception.

    A failure raises `LayoutError` naming the entry it concerns.
    """
    if layout.data_start % ALIGNMENT != 0:
        raise LayoutError(
            f"data start {layout.data_start} is not a multiple of {ALIGNMENT}"
        )

    expected_start = 0
    for entry in layout.entries:
        if entry.relative_start != expected_start:
            raise LayoutError(
                f"entry '{entry.name}' starts at {entry.relative_start}, "
                f"but the preceding entry ended at {expected_start}"
            )
        expected_start = entry.relative_end

        if entry.is_padding:
            if entry.dtype != PAD_DTYPE:
                raise LayoutError(
                    f"padding entry '{entry.name}' has dtype '{entry.dtype}', "
                    f"not '{PAD_DTYPE}'"
                )
            if len(entry.shape) != 1:
                raise LayoutError(
                    f"padding entry '{entry.name}' has shape "
                    f"{list(entry.shape)}, which is not one dimension"
                )
            if entry.shape[0] != entry.nbytes:
                raise LayoutError(
                    f"padding entry '{entry.name}' declares length "
                    f"{entry.shape[0]} over a span of {entry.nbytes}"
                )
            if entry.relative_end % ALIGNMENT != 0:
                raise LayoutError(
                    f"padding entry '{entry.name}' ends at absolute offset "
                    f"{layout.absolute_end(entry)}, which is not a multiple "
                    f"of {ALIGNMENT}"
                )
        elif entry.relative_start % ALIGNMENT != 0:
            raise LayoutError(
                f"real tensor '{entry.name}' starts at absolute offset "
                f"{layout.absolute_start(entry)}, which is not a multiple "
                f"of {ALIGNMENT}"
            )

    if layout.region_bytes != expected_start:
        raise LayoutError(
            f"the data region holds {layout.region_bytes} bytes, but the "
            f"entries tile {expected_start}"
        )


def _padding_for(offset: int) -> int:
    """Bytes needed to reach the next boundary from `offset`."""
    return (-offset) % ALIGNMENT


def _reject_duplicates(specs: Sequence[TensorSpec]) -> None:
    """Reject two tensors sharing one name.

    A duplicate would collapse into a single header entry while the data
    region still held both tensors' bytes, leaving an unindexed span. That
    is exactly what CF-6 forbids, so it is refused rather than laid out.
    """
    seen: set[str] = set()
    for spec in specs:
        if spec.name in seen:
            raise LayoutError(
                f"tensor '{spec.name}' appears more than once in one shard"
            )
        seen.add(spec.name)


def _validate(spec: TensorSpec, index: int) -> TensorSpec:
    """Return `spec` unchanged, or raise `LayoutError` naming it."""
    where = f"tensor {index}"

    if not isinstance(spec, TensorSpec):
        raise LayoutError(f"{where} is not a TensorSpec")

    where = f"tensor '{spec.name}'" if spec.name else where

    if not isinstance(spec.name, str) or not spec.name:
        raise LayoutError(f"{where} has no name")
    if spec.name.startswith(PAD_PREFIX):
        raise LayoutError(
            f"tensor '{spec.name}' carries the reserved padding prefix "
            f"'{PAD_PREFIX}'"
        )
    if not isinstance(spec.dtype, str) or not spec.dtype:
        raise LayoutError(f"tensor '{spec.name}' has no dtype")
    if not isinstance(spec.shape, tuple):
        raise LayoutError(
            f"tensor '{spec.name}' has shape {spec.shape!r}, which is not a "
            "tuple of integers"
        )
    for dimension in spec.shape:
        if isinstance(dimension, bool) or not isinstance(dimension, int):
            raise LayoutError(
                f"tensor '{spec.name}' has shape {list(spec.shape)}, which "
                "is not a tuple of integers"
            )
        if dimension < 0:
            raise LayoutError(
                f"tensor '{spec.name}' has negative dimension {dimension}"
            )
    if isinstance(spec.nbytes, bool) or not isinstance(spec.nbytes, int):
        raise LayoutError(
            f"tensor '{spec.name}' has byte count {spec.nbytes!r}, which is "
            "not an integer"
        )
    if spec.nbytes < 0:
        raise LayoutError(
            f"tensor '{spec.name}' has negative byte count {spec.nbytes}"
        )
    return spec
