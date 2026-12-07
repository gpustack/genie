"""Pure MLX-compatible 64-byte header-aligned layout arithmetic for one output shard.

Every output shard aligns its data region start (`8 + len(header_bytes)`) to
a 64-byte boundary by padding the safetensors JSON header with trailing ASCII
spaces (`0x20`), which is valid under the official safetensors specification
and gives Genie zero-copy `mmap` alignment without inserting any virtual
`__genie_align_*` tensor entries.

Inside the data region, tensors are deterministically ordered so 64B- and
16B-aligned multi-dimensional weight tensors (quantized `.weight` packs,
dense BF16/F32 weight matrices, 3D expert banks) come first and any small 1D
or non-16B-multiple tail tensors come last. Consequently, every GPU weight
tensor starts on a 16-byte (and typically 64-byte) file offset while keeping
100% strict-load compatibility with `genie`, `mlx-lm`, `mlx-vlm`, `omlx`,
and `splash`.

This module does arithmetic and header serialization only. It opens no
file, reads no tensor payload and names no host path. Expected failures
are `LayoutError`.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass

# Data region start (`8 + header_len`) is padded with trailing ASCII spaces
# to a 64-byte boundary for zero-copy mmap access.
ALIGNMENT = 64

# Required absolute file-offset alignment for GPU quantized weight tensors and
# multi-dimensional 16B-multiple weight matrices (`uint4`/`float4` Metal loads).
WEIGHT_ALIGNMENT = 16

# Legacy virtual padding prefix; reserved and rejected so newly written shards
# never emit non-standard keys that break strict MLX weight loaders.
PAD_PREFIX = "__genie_align_"

# Legacy constants retained for validation/import compatibility.
PAD_SEQUENCE_WIDTH = 6
PAD_DTYPE = "U8"

# A safetensors file opens with the header length as eight little-endian
# bytes, so the header occupies the same eight bytes the format reserves.
HEADER_LENGTH_BYTES = 8

# Header padding is spaces only. These bytes are header whitespace, not
# data-region bytes.
HEADER_PAD_BYTE = 0x20

_AUX_SUFFIXES = (".scales", ".biases", "_scales", "_biases")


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


def _tensor_order_key(spec: TensorSpec) -> tuple[int, int]:
    """Return a stable priority key placing aligned multi-D weights first.

    Tiers (preserving caller order within each tier):
      0: multi-D (`ndim >= 2`), `nbytes % 64 == 0` (64B-aligned matrices/banks)
      1: multi-D (`ndim >= 2`), `nbytes % 16 == 0` (16B-aligned matrices)
      2: multi-D (`ndim >= 2`), non-16B-multiple (primary weights before scales/biases)
      3: 1D/0D (`ndim < 2`), `nbytes % 64 == 0` (64B-aligned vectors/norms)
      4: 1D/0D (`ndim < 2`), `nbytes % 16 == 0` (16B-aligned vectors)
      5: 1D/0D (`ndim < 2`), non-16B-multiple tail tensors (always last)
    """
    is_multi_d = len(spec.shape) >= 2
    is_aux = 1 if spec.name.endswith(_AUX_SUFFIXES) else 0
    if is_multi_d:
        if spec.nbytes % ALIGNMENT == 0:
            return (0, 0)
        if spec.nbytes % WEIGHT_ALIGNMENT == 0:
            return (1, 0)
        return (2, is_aux)
    if spec.nbytes % ALIGNMENT == 0:
        return (3, 0)
    if spec.nbytes % WEIGHT_ALIGNMENT == 0:
        return (4, 0)
    return (5, 0)


def order_tensors(specs: Sequence[TensorSpec]) -> tuple[TensorSpec, ...]:
    """Deterministically order tensors so GPU weights stay 16B/64B-aligned."""
    return tuple(sorted(specs, key=_tensor_order_key))


def plan_layout(tensors: Sequence[TensorSpec]) -> ShardLayout:
    """Lay out real tensors with 64B header padding and zero virtual pad entries.

    Tensors are ordered with 64B/16B-aligned multi-dimensional weights first
    and small 1D / non-16B-multiple tail tensors last, then packed contiguously
    without inserting any `__genie_align_*` entries.

    Every expected failure is a `LayoutError` naming the offending
    tensor. Malformed input raises nothing else.
    """
    checked = tuple(_validate(spec, index) for index, spec in enumerate(tensors))
    _reject_duplicates(checked)
    ordered = order_tensors(checked)

    entries: list[LayoutEntry] = []
    offset = 0

    for spec in ordered:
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

    return ShardLayout(
        header_bytes=serialize_header(entries), entries=tuple(entries)
    )


def serialize_header(entries: Sequence[LayoutEntry]) -> bytes:
    """Return the header JSON padded with spaces to a 64-aligned data start.

    Only spaces are added, and only to the end. The number of spaces
    depends on the header length alone.
    """
    document = {entry.name: entry.header_value() for entry in entries}
    encoded = json.dumps(document, separators=(",", ":")).encode("utf-8")

    total = HEADER_LENGTH_BYTES + len(encoded)
    spaces = (-total) % ALIGNMENT
    return encoded + bytes([HEADER_PAD_BYTE]) * spaces


def padding_entry_lengths(tensors: Sequence[TensorSpec]) -> tuple[int, ...]:
    """Return virtual padding lengths (always empty under pure MLX layout)."""
    checked = tuple(_validate(spec, index) for index, spec in enumerate(tensors))
    _reject_duplicates(checked)
    return ()


def check_layout(layout: ShardLayout) -> None:
    """Check a planned layout against the pure MLX 64B-header-padded rules.

    Enforces:
    - `data_start % 64 == 0`
    - zero `__genie_align_*` or virtual padding entries
    - contiguous non-overlapping tiling covering `region_bytes` exactly
    - every quantized `U32` weight tensor and every 16B-multiple multi-D weight
      tensor starts on a 16-byte absolute file offset.

    A failure raises `LayoutError` naming the entry it concerns.
    """
    if layout.data_start % ALIGNMENT != 0:
        raise LayoutError(
            f"data start {layout.data_start} is not a multiple of {ALIGNMENT}"
        )

    expected_start = 0
    for entry in layout.entries:
        if entry.is_padding or entry.name.startswith(PAD_PREFIX):
            raise LayoutError(
                f"virtual padding entry '{entry.name}' is forbidden in pure MLX layout"
            )
        if entry.relative_start != expected_start:
            raise LayoutError(
                f"entry '{entry.name}' starts at {entry.relative_start}, "
                f"but the preceding entry ended at {expected_start}"
            )
        expected_start = entry.relative_end

        requires_weight_align = len(entry.shape) >= 2 and (
            entry.dtype == "U32" or entry.nbytes % WEIGHT_ALIGNMENT == 0
        )
        if requires_weight_align and layout.absolute_start(entry) % WEIGHT_ALIGNMENT != 0:
            raise LayoutError(
                f"weight tensor '{entry.name}' starts at absolute offset "
                f"{layout.absolute_start(entry)}, which is not a multiple "
                f"of {WEIGHT_ALIGNMENT}"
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
