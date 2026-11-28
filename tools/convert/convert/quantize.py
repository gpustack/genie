"""The BF16 to affine 4/5/6/8-bit group 64 transform for one quantized module.

`quantized_specs` is pure arithmetic over a source header entry: it
derives the three emitted specs the format fixes. A packed `.weight` of
32-bit container type (`U32`) with shape `[out, in * bits / 32]`, and
`.scales` and `.biases` of bfloat16 with shape `[out, in / group_size]`.
The stored byte counts follow from those shapes, so no caller supplies a
byte count that could disagree.

`quantize_block` supports `bits in {4, 5, 6, 8}` with an optional per-input-
channel `pre_scales` vector for AWQ pre-scaling. When `backend="auto"`
(the default), it uses the installed MLX build on the default device if
available and falls back to the pure-Python stdlib implementation
(`quantize_block_stdlib`) otherwise, keeping the `--method rtn` path
functional with Python 3.11+ stdlib only. Native runtimes are imported
lazily inside the call so importing this module loads no native runtime.

A block is a run of whole output rows at the tensor's full input width,
never a slice across the input axis. The format groups the input axis,
so a block that keeps every input column carries whole groups and its
three payloads are exactly the rows the same transform would produce
for those rows of the whole tensor. `quantize_payload` is that same call
over the whole shape, so one algorithm serves both and a caller never
picks between two transforms.

The dequantizer contract is `value = packed * scale + bias`, with scales
and biases stored as bfloat16, matching `mlx.core.dequantize`.

Expected failures are `QuantizeError`; malformed input raises nothing
else.
"""

from __future__ import annotations

import importlib
import math
import struct
from collections.abc import Sequence

from .layout import TensorSpec

PACKED_DTYPE = "U32"
SCALES_DTYPE = "BF16"
SCALES_SUFFIX = ".scales"
BIASES_SUFFIX = ".biases"

# Bytes per element of the emitted and decoded tensors.
PACKED_ITEM_BYTES = 4
BF16_ITEM_BYTES = 2
F32_ITEM_BYTES = 4

SUPPORTED_BITS = (4, 5, 6, 8)
SUPPORTED_GROUP_SIZE = 64

_SOURCE_FORMAT_DTYPES: dict[str, tuple[str, ...]] = {
    "bf16": ("BF16",),
    "f16": ("F16",),
    "f32": ("F32",),
    "fp8": ("F8_E4M3", "F8_E4M3FN"),
    "nvfp4": ("U8",),
    "mxfp4": ("U8",),
    "mxfp8": ("F8_E4M3", "F8_E4M3FN", "U8"),
}
_HALF_BYTE_SOURCE_FORMATS = ("nvfp4", "mxfp4")


class QuantizeError(Exception):
    """A source tensor cannot take the affine group-64 quantized form."""


def packed_cols(in_features: int, bits: int) -> int:
    """Return the number of U32 words per row for `in_features` at `bits`."""
    if bits not in SUPPORTED_BITS:
        raise QuantizeError(
            f"supported bit widths are {SUPPORTED_BITS}, got bits={bits}"
        )
    if (in_features * bits) % 32 != 0:
        raise QuantizeError(
            f"input dimension {in_features} does not fill whole 32-bit words "
            f"at {bits} bits"
        )
    return (in_features * bits) // 32


def packed_row_bytes(in_features: int, bits: int) -> int:
    """Return the packed byte count per row for `in_features` at `bits`."""
    return packed_cols(in_features, bits) * PACKED_ITEM_BYTES


def quantized_specs(
    key: str,
    dtype: str,
    shape: tuple[int, ...],
    *,
    group_size: int,
    bits: int,
    is_nvfp4: bool = False,
    source_format: str | None = None,
) -> tuple[TensorSpec, ...]:
    """Return the three emitted specs for one quantized source tensor.

    The source tensor must be two-dimensional (or three-dimensional for MoE
    expert banks), bfloat16 by default (or match `source_format` when provided,
    such as `f16`, `f32`, `fp8`, `nvfp4`, `mxfp4`, or `mxfp8`), and have an
    unpacked input dimension divisible by the group size and packing word
    width. The emitted byte counts are derived here and nowhere else, so the
    layout planner and the writer cannot disagree with them.
    """
    from .reconcile import quantized_module_keys

    if bits not in SUPPORTED_BITS:
        raise QuantizeError(
            f"'{key}': supported bit widths are 4, 5, 6, or 8, got bits={bits}"
        )
    if group_size <= 0:
        raise QuantizeError(
            f"'{key}': group size must be positive, got group_size={group_size}"
        )

    effective_format = (
        source_format
        if source_format is not None
        else ("nvfp4" if is_nvfp4 else None)
    )
    if effective_format is None:
        if dtype != "BF16":
            raise QuantizeError(
                f"'{key}': a quantized source tensor is bfloat16, got '{dtype}'"
            )
    else:
        allowed_dtypes = _SOURCE_FORMAT_DTYPES.get(effective_format)
        if allowed_dtypes is None:
            raise QuantizeError(
                f"'{key}': unsupported source format '{effective_format}'"
            )
        if dtype not in allowed_dtypes:
            raise QuantizeError(
                f"'{key}': a {effective_format.upper()} quantized source tensor "
                f"expects dtype in {allowed_dtypes}, got '{dtype}'"
            )
    if len(shape) not in (2, 3):
        raise QuantizeError(
            f"'{key}': a quantized source tensor is two-dimensional or "
            f"three-dimensional, got shape {list(shape)}"
        )

    leading = shape[:-1]
    is_packed_fp4 = effective_format in _HALF_BYTE_SOURCE_FORMATS
    in_features = shape[-1] * 2 if is_packed_fp4 else shape[-1]
    if in_features % group_size != 0:
        raise QuantizeError(
            f"'{key}': input dimension {in_features} is not divisible by "
            f"group size {group_size}"
        )
    if (in_features * bits) % 32 != 0:
        raise QuantizeError(
            f"'{key}': input dimension {in_features} does not fill whole "
            f"32-bit words at {bits} bits"
        )

    words = (in_features * bits) // 32
    groups = in_features // group_size
    leading_rows = 1
    for dim in leading:
        leading_rows *= dim

    weight_name, scales_name, biases_name = quantized_module_keys(key)
    packed = TensorSpec(
        name=weight_name,
        dtype=PACKED_DTYPE,
        shape=(*leading, words),
        nbytes=leading_rows * words * PACKED_ITEM_BYTES,
    )
    scales = TensorSpec(
        name=scales_name,
        dtype=SCALES_DTYPE,
        shape=(*leading, groups),
        nbytes=leading_rows * groups * BF16_ITEM_BYTES,
    )
    biases = TensorSpec(
        name=biases_name,
        dtype=SCALES_DTYPE,
        shape=scales.shape,
        nbytes=scales.nbytes,
    )
    return (packed, scales, biases)


def bf16_u16_to_f32(u16: int) -> float:
    """Decode one raw IEEE bfloat16 16-bit integer to Python float."""
    return struct.unpack("<f", struct.pack("<I", (u16 & 0xFFFF) << 16))[0]


def f32_to_bf16_u16(value: float) -> int:
    """Encode one float to raw bfloat16 u16 using round-to-nearest-even."""
    u32 = struct.unpack("<I", struct.pack("<f", value))[0]
    if (u32 & 0x7FFFFFFF) > 0x7F800000:
        return ((u32 >> 16) | 0x0040) & 0xFFFF
    rounding = 0x7FFF + ((u32 >> 16) & 1)
    return ((u32 + rounding) >> 16) & 0xFFFF


def pack_values(values: Sequence[int], bits: int) -> bytes:
    """Pack unsigned quantized integers into MLX little-endian U32 bytes.

    - 4-bit: 2 weights per byte (`q0 | (q1 << 4)`), 8 weights per u32.
    - 5-bit: contiguous little-endian bitstream, 8 weights per 5 bytes
      (64 weights = 40 bytes = 10 u32 words).
    - 6-bit: contiguous little-endian bitstream, 4 weights per 3 bytes
      (`b0 = q0 | ((q1 & 0x3) << 6)`, `b1 = (q1 >> 2) | ((q2 & 0xF) << 4)`,
      `b2 = (q2 >> 4) | (q3 << 2)`), 16 weights per 3 u32 words (64 weights
      = 48 bytes = 12 u32 words).
    - 8-bit: 1 uint8 per weight, 4 weights per u32.
    """
    if bits not in SUPPORTED_BITS:
        raise QuantizeError(
            f"supported bit widths are {SUPPORTED_BITS}, got bits={bits}"
        )
    count = len(values)
    if (count * bits) % 32 != 0:
        raise QuantizeError(
            f"value count {count} does not fill whole 32-bit words at {bits} bits"
        )
    qmax = (1 << bits) - 1
    out = bytearray((count * bits) // 8)
    if bits == 4:
        pos = 0
        for i in range(0, count, 2):
            q0 = values[i]
            q1 = values[i + 1]
            if q0 < 0 or q0 > qmax or q1 < 0 or q1 > qmax:
                raise QuantizeError(f"4-bit value out of range: ({q0}, {q1})")
            out[pos] = q0 | (q1 << 4)
            pos += 1
    elif bits == 5:
        pos = 0
        for i in range(0, count, 8):
            q0, q1, q2, q3, q4, q5, q6, q7 = (
                values[i],
                values[i + 1],
                values[i + 2],
                values[i + 3],
                values[i + 4],
                values[i + 5],
                values[i + 6],
                values[i + 7],
            )
            if (
                q0 < 0 or q0 > qmax
                or q1 < 0 or q1 > qmax
                or q2 < 0 or q2 > qmax
                or q3 < 0 or q3 > qmax
                or q4 < 0 or q4 > qmax
                or q5 < 0 or q5 > qmax
                or q6 < 0 or q6 > qmax
                or q7 < 0 or q7 > qmax
            ):
                raise QuantizeError(
                    f"5-bit value out of range: "
                    f"({q0}, {q1}, {q2}, {q3}, {q4}, {q5}, {q6}, {q7})"
                )
            out[pos] = q0 | ((q1 & 0x07) << 5)
            out[pos + 1] = (q1 >> 3) | (q2 << 2) | ((q3 & 0x01) << 7)
            out[pos + 2] = (q3 >> 1) | ((q4 & 0x0F) << 4)
            out[pos + 3] = (q4 >> 4) | (q5 << 1) | ((q6 & 0x03) << 6)
            out[pos + 4] = (q6 >> 2) | (q7 << 3)
            pos += 5
    elif bits == 6:
        pos = 0
        for i in range(0, count, 4):
            q0, q1, q2, q3 = values[i], values[i + 1], values[i + 2], values[i + 3]
            if (
                q0 < 0 or q0 > qmax
                or q1 < 0 or q1 > qmax
                or q2 < 0 or q2 > qmax
                or q3 < 0 or q3 > qmax
            ):
                raise QuantizeError(
                    f"6-bit value out of range: ({q0}, {q1}, {q2}, {q3})"
                )
            out[pos] = q0 | ((q1 & 0x3) << 6)
            out[pos + 1] = (q1 >> 2) | ((q2 & 0xF) << 4)
            out[pos + 2] = (q2 >> 4) | (q3 << 2)
            pos += 3
    else:  # bits == 8
        for i, q in enumerate(values):
            if q < 0 or q > qmax:
                raise QuantizeError(f"8-bit value out of range: {q}")
            out[i] = q
    return bytes(out)


def unpack_values(packed: bytes, count: int, bits: int) -> list[int]:
    """Unpack MLX little-endian U32 bytes back to unsigned integer codes."""
    if bits not in SUPPORTED_BITS:
        raise QuantizeError(
            f"supported bit widths are {SUPPORTED_BITS}, got bits={bits}"
        )
    if (count * bits) % 32 != 0:
        raise QuantizeError(
            f"value count {count} does not fill whole 32-bit words at {bits} bits"
        )
    expected_bytes = (count * bits) // 8
    if len(packed) != expected_bytes:
        raise QuantizeError(
            f"packed buffer has {len(packed)} bytes, expected {expected_bytes} "
            f"for {count} values at {bits} bits"
        )
    out = [0] * count
    if bits == 4:
        for i, byte in enumerate(packed):
            out[2 * i] = byte & 0xF
            out[2 * i + 1] = (byte >> 4) & 0xF
    elif bits == 5:
        j = 0
        for i in range(0, expected_bytes, 5):
            b0 = packed[i]
            b1 = packed[i + 1]
            b2 = packed[i + 2]
            b3 = packed[i + 3]
            b4 = packed[i + 4]
            out[j] = b0 & 0x1F
            out[j + 1] = ((b0 >> 5) & 0x07) | ((b1 & 0x03) << 3)
            out[j + 2] = (b1 >> 2) & 0x1F
            out[j + 3] = ((b1 >> 7) & 0x01) | ((b2 & 0x0F) << 1)
            out[j + 4] = ((b2 >> 4) & 0x0F) | ((b3 & 0x01) << 4)
            out[j + 5] = (b3 >> 1) & 0x1F
            out[j + 6] = ((b3 >> 6) & 0x03) | ((b4 & 0x07) << 2)
            out[j + 7] = (b4 >> 3) & 0x1F
            j += 8
    elif bits == 6:
        j = 0
        for i in range(0, expected_bytes, 3):
            b0 = packed[i]
            b1 = packed[i + 1]
            b2 = packed[i + 2]
            out[j] = b0 & 0x3F
            out[j + 1] = ((b0 >> 6) & 0x3) | ((b1 & 0xF) << 2)
            out[j + 2] = ((b1 >> 4) & 0xF) | ((b2 & 0x3) << 4)
            out[j + 3] = (b2 >> 2) & 0x3F
            j += 4
    else:  # bits == 8
        out = list(packed)
    return out


def _validate_block_inputs(
    payload: bytes | bytearray | memoryview,
    shape: tuple[int, int],
    *,
    group_size: int,
    bits: int,
    pre_scales: Sequence[float] | None,
) -> tuple[int, int]:
    if bits not in SUPPORTED_BITS:
        raise QuantizeError(
            f"the transform supports 4, 5, 6, or 8-bit packing, got bits={bits}"
        )
    if group_size <= 0:
        raise QuantizeError(
            f"group size must be positive, got group_size={group_size}"
        )
    if len(shape) != 2:
        raise QuantizeError(
            f"expected a two-dimensional block shape, got {list(shape)}"
        )
    out_features, in_features = shape
    if out_features < 0 or in_features <= 0:
        raise QuantizeError(f"invalid block shape {list(shape)}")
    if in_features % group_size != 0:
        raise QuantizeError(
            f"input dimension {in_features} is not divisible by group size {group_size}"
        )
    if (in_features * bits) % 32 != 0:
        raise QuantizeError(
            f"input dimension {in_features} does not fill whole 32-bit words "
            f"at {bits} bits"
        )
    expected = out_features * in_features * BF16_ITEM_BYTES
    if len(payload) != expected:
        raise QuantizeError(
            f"payload holds {len(payload)} bytes, but shape {list(shape)} "
            f"at two bytes per element needs {expected}"
        )
    if pre_scales is not None and len(pre_scales) != in_features:
        raise QuantizeError(
            f"pre_scales holds {len(pre_scales)} entries, expected {in_features}"
        )
    return out_features, in_features


def quantize_block_stdlib(
    payload: bytes | bytearray | memoryview,
    shape: tuple[int, int],
    *,
    group_size: int,
    bits: int,
    pre_scales: Sequence[float] | None = None,
) -> tuple[bytes, bytes, bytes]:
    """Pure-Python stdlib affine group quantizer matching MLX wire layout.

    Uses zero third-party imports. For each group of `group_size` BF16
    weights along the input axis:
    - applies optional `pre_scales[col]` (converted via BF16)
    - computes `bias = bf16(min)`, `scale = bf16((max - min) / (2^bits - 1))`
    - quantizes `q = clamp(round((w - bias) / scale), 0, 2^bits - 1)`
    - packs `q` into MLX little-endian `U32` layout.
    """
    out_features, in_features = _validate_block_inputs(
        payload, shape, group_size=group_size, bits=bits, pre_scales=pre_scales
    )
    qmax = (1 << bits) - 1
    groups_per_row = in_features // group_size
    u16_all = struct.unpack(f"<{out_features * in_features}H", payload)

    packed_out = bytearray()
    scales_u16: list[int] = []
    biases_u16: list[int] = []

    for row in range(out_features):
        row_base = row * in_features
        row_qs: list[int] = []
        for g in range(groups_per_row):
            g_start = g * group_size
            vals: list[float] = []
            for offset in range(group_size):
                col = g_start + offset
                val = bf16_u16_to_f32(u16_all[row_base + col])
                if pre_scales is not None:
                    val = bf16_u16_to_f32(f32_to_bf16_u16(val * pre_scales[col]))
                vals.append(val)

            vmin = min(vals)
            vmax = max(vals)
            span = vmax - vmin
            if span == 0.0 or not math.isfinite(span):
                scale_u16 = f32_to_bf16_u16(1.0)
                bias_u16 = f32_to_bf16_u16(vmin if math.isfinite(vmin) else 0.0)
                s = bf16_u16_to_f32(scale_u16)
                b = bf16_u16_to_f32(bias_u16)
                row_qs.extend(0 for _ in range(group_size))
            else:
                raw_scale = span / qmax
                scale_u16 = f32_to_bf16_u16(raw_scale)
                bias_u16 = f32_to_bf16_u16(vmin)
                s = bf16_u16_to_f32(scale_u16)
                b = bf16_u16_to_f32(bias_u16)
                if s == 0.0:
                    row_qs.extend(0 for _ in range(group_size))
                else:
                    inv_s = 1.0 / s
                    for val in vals:
                        q = int(round((val - b) * inv_s))
                        if q < 0:
                            q = 0
                        elif q > qmax:
                            q = qmax
                        row_qs.append(q)
            scales_u16.append(scale_u16)
            biases_u16.append(bias_u16)

        packed_out.extend(pack_values(row_qs, bits))

    scales_bytes = struct.pack(f"<{len(scales_u16)}H", *scales_u16)
    biases_bytes = struct.pack(f"<{len(biases_u16)}H", *biases_u16)
    return bytes(packed_out), scales_bytes, biases_bytes


def dequantize_block_stdlib(
    packed: bytes | bytearray,
    scales: bytes | bytearray,
    biases: bytes | bytearray,
    shape: tuple[int, int],
    *,
    group_size: int,
    bits: int,
) -> list[float]:
    """Dequantize one affine quantized block to flat row-major floats."""
    if bits not in SUPPORTED_BITS:
        raise QuantizeError(
            f"supported bit widths are {SUPPORTED_BITS}, got bits={bits}"
        )
    out_features, in_features = shape
    if in_features % group_size != 0 or (in_features * bits) % 32 != 0:
        raise QuantizeError(
            f"shape {list(shape)} is incompatible with group_size={group_size}, "
            f"bits={bits}"
        )
    groups_per_row = in_features // group_size
    row_packed_bytes = packed_row_bytes(in_features, bits)
    expected_packed = out_features * row_packed_bytes
    expected_aux = out_features * groups_per_row * BF16_ITEM_BYTES
    if len(packed) != expected_packed:
        raise QuantizeError(
            f"packed holds {len(packed)} bytes, expected {expected_packed}"
        )
    if len(scales) != expected_aux or len(biases) != expected_aux:
        raise QuantizeError(
            f"scales and biases hold {len(scales)} and {len(biases)} bytes, "
            f"expected {expected_aux}"
        )

    scales_u16 = struct.unpack(f"<{out_features * groups_per_row}H", scales)
    biases_u16 = struct.unpack(f"<{out_features * groups_per_row}H", biases)

    out: list[float] = []
    for row in range(out_features):
        row_bytes = packed[row * row_packed_bytes : (row + 1) * row_packed_bytes]
        qs = unpack_values(bytes(row_bytes), in_features, bits)
        for g in range(groups_per_row):
            idx = row * groups_per_row + g
            s = bf16_u16_to_f32(scales_u16[idx])
            b = bf16_u16_to_f32(biases_u16[idx])
            base = g * group_size
            for offset in range(group_size):
                val = qs[base + offset] * s + b
                out.append(bf16_u16_to_f32(f32_to_bf16_u16(val)))
    return out


def _load(name: str):
    """Import a backend dependency at call time, never at package import."""
    try:
        return importlib.import_module(name)
    except ImportError as exc:  # pragma: no cover - environment guard
        raise QuantizeError(
            f"the installed {name.split('.')[0]} build is unavailable: {exc}"
        ) from None


def _try_load(name: str):
    """Attempt a lazy import and return None when unavailable."""
    try:
        return importlib.import_module(name)
    except ImportError:
        return None


def quantize_payload(
    payload: bytes,
    shape: tuple[int, int],
    *,
    group_size: int,
    bits: int,
    pre_scales: Sequence[float] | None = None,
    backend: str = "auto",
) -> tuple[bytes, bytes, bytes]:
    """Quantize one whole bfloat16 tensor and return its three payloads."""
    return quantize_block(
        payload,
        shape,
        group_size=group_size,
        bits=bits,
        pre_scales=pre_scales,
        backend=backend,
    )


def quantize_block(
    payload: bytes,
    shape: tuple[int, int],
    *,
    group_size: int,
    bits: int,
    pre_scales: Sequence[float] | None = None,
    backend: str = "auto",
) -> tuple[bytes, bytes, bytes]:
    """Quantize one run of whole output rows and return its three payloads.

    `shape` is the block's own shape, not the source tensor's: a block
    spans output rows at the full input width, so its input columns are
    the whole group axis and no group is cut in half.

    `backend`:
    - `"auto"` (default): uses `mlx.core.quantize` when both `numpy` and
      `mlx.core` are installed, otherwise falls back to the pure-Python
      stdlib implementation (`quantize_block_stdlib`).
    - `"stdlib"`: always uses `quantize_block_stdlib` with zero third-party
      imports.
    - `"mlx"`: requires `numpy` and `mlx.core`, raising `QuantizeError` if
      either is absent.
    """
    out_features, in_features = _validate_block_inputs(
        payload, shape, group_size=group_size, bits=bits, pre_scales=pre_scales
    )
    if backend not in ("auto", "stdlib", "mlx"):
        raise QuantizeError(f"unknown quantize backend '{backend}'")
    if backend == "stdlib":
        return quantize_block_stdlib(
            payload, shape, group_size=group_size, bits=bits, pre_scales=pre_scales
        )

    if backend == "auto":
        np = _try_load("numpy")
        mx = _try_load("mlx.core") if np is not None else None
        if np is None or mx is None:
            return quantize_block_stdlib(
                payload,
                shape,
                group_size=group_size,
                bits=bits,
                pre_scales=pre_scales,
            )
    else:
        np = _load("numpy")
        mx = _load("mlx.core")

    source_u16 = np.frombuffer(payload, dtype=np.uint16)
    source = mx.array(source_u16).view(mx.bfloat16).reshape(shape)
    if pre_scales is not None:
        scale_vec = mx.array(
            np.asarray(pre_scales, dtype=np.float32)
        ).reshape((1, in_features))
        source = (source.astype(mx.float32) * scale_vec).astype(mx.bfloat16)

    packed, scales, biases = mx.quantize(
        source, group_size=group_size, bits=bits, mode="affine"
    )
    mx.eval(packed, scales, biases)

    packed_bytes = np.array(packed.view(mx.uint8), copy=True).tobytes()
    scales_bytes = np.array(scales.view(mx.uint8), copy=True).tobytes()
    biases_bytes = np.array(biases.view(mx.uint8), copy=True).tobytes()

    # The device buffer pool would otherwise keep the multi-gigabyte
    # input cached for the next call, and resident size would climb
    # instead of returning between tensors.
    mx.clear_cache()

    expected_packed = out_features * packed_row_bytes(in_features, bits)
    expected_aux = out_features * (in_features // group_size) * BF16_ITEM_BYTES
    for name, got, expected in (
        ("packed", packed_bytes, expected_packed),
        ("scales", scales_bytes, expected_aux),
        ("biases", biases_bytes, expected_aux),
    ):
        if len(got) != expected:
            raise QuantizeError(
                f"the quantizer returned {len(got)} bytes for '{name}', but "
                f"the layout fixes {expected}"
            )
    return packed_bytes, scales_bytes, biases_bytes


def _validate_f32_block_inputs(
    payload: bytes | bytearray | memoryview,
    shape: tuple[int, int],
    *,
    group_size: int,
    bits: int,
    pre_scales: Sequence[float] | None,
) -> tuple[int, int]:
    if bits not in SUPPORTED_BITS:
        raise QuantizeError(
            f"the transform supports 4, 5, 6, or 8-bit packing, got bits={bits}"
        )
    if group_size <= 0:
        raise QuantizeError(
            f"group size must be positive, got group_size={group_size}"
        )
    if len(shape) != 2:
        raise QuantizeError(
            f"expected a two-dimensional block shape, got {list(shape)}"
        )
    out_features, in_features = shape
    if out_features < 0 or in_features <= 0:
        raise QuantizeError(f"invalid block shape {list(shape)}")
    if in_features % group_size != 0:
        raise QuantizeError(
            f"input dimension {in_features} is not divisible by group size {group_size}"
        )
    if (in_features * bits) % 32 != 0:
        raise QuantizeError(
            f"input dimension {in_features} does not fill whole 32-bit words "
            f"at {bits} bits"
        )
    expected = out_features * in_features * F32_ITEM_BYTES
    if len(payload) != expected:
        raise QuantizeError(
            f"F32 payload holds {len(payload)} bytes, but shape {list(shape)} "
            f"at four bytes per element needs {expected}"
        )
    if pre_scales is not None and len(pre_scales) != in_features:
        raise QuantizeError(
            f"pre_scales holds {len(pre_scales)} entries, expected {in_features}"
        )
    return out_features, in_features


def _to_f32_scalar(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def quantize_block_f32_stdlib(
    payload: bytes | bytearray | memoryview,
    shape: tuple[int, int],
    *,
    group_size: int,
    bits: int,
    pre_scales: Sequence[float] | None = None,
) -> tuple[bytes, bytes, bytes]:
    """Pure-Python stdlib affine group quantizer directly from full-precision `F32`.

    Computes `BF16` scales and biases matching the MLX affine wire contract and
    quantizes each full-precision `float32` weight directly against the stored
    `BF16` `(scale, bias)` without pre-truncating source weights to `BF16`.
    """
    out_features, in_features = _validate_f32_block_inputs(
        payload, shape, group_size=group_size, bits=bits, pre_scales=pre_scales
    )
    qmax = (1 << bits) - 1
    groups_per_row = in_features // group_size
    f32_all = struct.unpack(f"<{out_features * in_features}f", payload)
    ps_f32 = [_to_f32_scalar(float(v)) for v in pre_scales] if pre_scales is not None else None

    packed_out = bytearray()
    scales_u16: list[int] = []
    biases_u16: list[int] = []

    for row in range(out_features):
        row_base = row * in_features
        row_qs: list[int] = []
        for g in range(groups_per_row):
            g_start = g * group_size
            vals: list[float] = []
            for offset in range(group_size):
                col = g_start + offset
                val = f32_all[row_base + col]
                if not math.isfinite(val):
                    raise QuantizeError(
                        "F32 quantize block contains non-finite value (NaN or Inf)"
                    )
                if ps_f32 is not None:
                    val = _to_f32_scalar(val * ps_f32[col])
                    if not math.isfinite(val):
                        raise QuantizeError(
                            "pre-scaled F32 quantize block contains non-finite value"
                        )
                vals.append(val)

            vmin = min(vals)
            vmax = max(vals)
            span = _to_f32_scalar(vmax - vmin)
            if span == 0.0 or not math.isfinite(span):
                scale_u16 = f32_to_bf16_u16(1.0)
                bias_u16 = f32_to_bf16_u16(vmin if math.isfinite(vmin) else 0.0)
                row_qs.extend(0 for _ in range(group_size))
            else:
                raw_scale = _to_f32_scalar(span / float(qmax))
                scale_u16 = f32_to_bf16_u16(raw_scale)
                bias_u16 = f32_to_bf16_u16(vmin)
                s = bf16_u16_to_f32(scale_u16)
                b = bf16_u16_to_f32(bias_u16)
                if s == 0.0:
                    row_qs.extend(0 for _ in range(group_size))
                else:
                    for val in vals:
                        q = int(round(_to_f32_scalar(_to_f32_scalar(val - b) / s)))
                        if q < 0:
                            q = 0
                        elif q > qmax:
                            q = qmax
                        row_qs.append(q)
            scales_u16.append(scale_u16)
            biases_u16.append(bias_u16)

        packed_out.extend(pack_values(row_qs, bits))

    scales_bytes = struct.pack(f"<{len(scales_u16)}H", *scales_u16)
    biases_bytes = struct.pack(f"<{len(biases_u16)}H", *biases_u16)
    return bytes(packed_out), scales_bytes, biases_bytes


def _pack_u8_codes_np(np, q, bits: int) -> bytes:
    """Pack uint8 codes `[rows, in_features]` into MLX little-endian U32 bytes."""
    rows = q.shape[0]
    if bits == 4:
        q2 = q.reshape(rows, -1, 2)
        return (q2[:, :, 0] | (q2[:, :, 1] << np.uint8(4))).tobytes()
    if bits == 5:
        q8 = q.reshape(rows, -1, 8)
        b0 = q8[:, :, 0] | ((q8[:, :, 1] & np.uint8(0x07)) << np.uint8(5))
        b1 = (
            (q8[:, :, 1] >> np.uint8(3))
            | (q8[:, :, 2] << np.uint8(2))
            | ((q8[:, :, 3] & np.uint8(0x01)) << np.uint8(7))
        )
        b2 = (q8[:, :, 3] >> np.uint8(1)) | (
            (q8[:, :, 4] & np.uint8(0x0F)) << np.uint8(4)
        )
        b3 = (
            (q8[:, :, 4] >> np.uint8(4))
            | (q8[:, :, 5] << np.uint8(1))
            | ((q8[:, :, 6] & np.uint8(0x03)) << np.uint8(6))
        )
        b4 = (q8[:, :, 6] >> np.uint8(2)) | (q8[:, :, 7] << np.uint8(3))
        return np.stack((b0, b1, b2, b3, b4), axis=-1).tobytes()
    if bits == 6:
        q4 = q.reshape(rows, -1, 4)
        b0 = q4[:, :, 0] | ((q4[:, :, 1] & np.uint8(0x03)) << np.uint8(6))
        b1 = (q4[:, :, 1] >> np.uint8(2)) | (
            (q4[:, :, 2] & np.uint8(0x0F)) << np.uint8(4)
        )
        b2 = (q4[:, :, 2] >> np.uint8(4)) | (q4[:, :, 3] << np.uint8(2))
        return np.stack((b0, b1, b2), axis=-1).tobytes()
    return np.ascontiguousarray(q, dtype=np.uint8).tobytes()


def _f32_to_bf16_u16_np(np, arr):
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    rounded = ((u32 + rounding) >> np.uint32(16)).astype(np.uint16)
    nan_val = (
        ((u32 >> np.uint32(16)) | np.uint32(0x0040)) & np.uint32(0xFFFF)
    ).astype(np.uint16)
    return np.where(is_nan, nan_val, rounded)


def quantize_block_f32(
    payload: bytes | bytearray | memoryview,
    shape: tuple[int, int],
    *,
    group_size: int,
    bits: int,
    pre_scales: Sequence[float] | None = None,
    backend: str = "auto",
) -> tuple[bytes, bytes, bytes]:
    """Quantize one `F32` row-block directly into MLX affine `U32` + `BF16` scales/biases.

    Preserves full `F32` precision during group quantization rather than
    pre-truncating weights to `BF16`, while emitting exact `BF16` scales and
    biases compatible with `mlx.core.dequantize` and Genie Metal kernels.
    """
    out_features, in_features = _validate_f32_block_inputs(
        payload, shape, group_size=group_size, bits=bits, pre_scales=pre_scales
    )
    if backend not in ("auto", "stdlib", "mlx", "numpy"):
        raise QuantizeError(f"unknown quantize backend '{backend}'")
    if backend == "stdlib":
        return quantize_block_f32_stdlib(
            payload, shape, group_size=group_size, bits=bits, pre_scales=pre_scales
        )
    if backend == "auto":
        np = _try_load("numpy")
        if np is None:
            return quantize_block_f32_stdlib(
                payload, shape, group_size=group_size, bits=bits, pre_scales=pre_scales
            )
    else:
        np = _load("numpy")
        if backend == "mlx":
            _load("mlx.core")

    if out_features == 0:
        return b"", b"", b""

    qmax = (1 << bits) - 1
    groups_per_row = in_features // group_size
    w = np.frombuffer(payload, dtype="<f4").reshape(out_features, in_features)
    if not np.isfinite(w).all():
        raise QuantizeError(
            "F32 quantize block contains non-finite value (NaN or Inf)"
        )
    if pre_scales is not None:
        ps = np.asarray(pre_scales, dtype=np.float32).reshape(1, in_features)
        w = (w * ps).astype(np.float32, copy=False)
        if not np.isfinite(w).all():
            raise QuantizeError(
                "pre-scaled F32 quantize block contains non-finite value"
            )

    wg = w.reshape(out_features, groups_per_row, group_size)
    vmin = wg.min(axis=-1)
    vmax = wg.max(axis=-1)
    span = (vmax - vmin).astype(np.float32)

    degenerate = (span == np.float32(0.0)) | (~np.isfinite(span))
    raw_scale = np.where(degenerate, np.float32(1.0), (span / np.float32(qmax)).astype(np.float32))
    raw_bias = np.where(np.isfinite(vmin), vmin, np.float32(0.0))

    scales_u16 = _f32_to_bf16_u16_np(np, raw_scale)
    biases_u16 = _f32_to_bf16_u16_np(np, raw_bias)

    s_f32 = (scales_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    b_f32 = (biases_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)

    zero_q = degenerate | (s_f32 == np.float32(0.0))
    safe_s = np.where(zero_q, np.float32(1.0), s_f32)
    scaled = ((wg - b_f32[:, :, None]) / safe_s[:, :, None]).astype(np.float32)
    q = np.where(
        zero_q[:, :, None],
        np.float32(0.0),
        np.clip(np.rint(scaled), np.float32(0.0), np.float32(qmax)),
    ).astype(np.uint8)

    packed_bytes = _pack_u8_codes_np(np, q.reshape(out_features, in_features), bits)
    scales_bytes = scales_u16.astype("<u2", copy=False).tobytes()
    biases_bytes = biases_u16.astype("<u2", copy=False).tobytes()

    expected_packed = out_features * packed_row_bytes(in_features, bits)
    expected_aux = out_features * groups_per_row * BF16_ITEM_BYTES
    for name, got, expected in (
        ("packed", packed_bytes, expected_packed),
        ("scales", scales_bytes, expected_aux),
        ("biases", biases_bytes, expected_aux),
    ):
        if len(got) != expected:
            raise QuantizeError(
                f"the quantizer returned {len(got)} bytes for '{name}', but "
                f"the layout fixes {expected}"
            )
    return packed_bytes, scales_bytes, biases_bytes
