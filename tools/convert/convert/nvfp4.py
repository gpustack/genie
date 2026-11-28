"""Exact ModelOpt / Thinking Machines NVFP4 dequantizer.

Implements exact FP4 E2M1 + FP8 E4M3FN per-16 sub-block + outer tensor scale
dequantization for both 2D `[out, in_packed]` and 3D
`[num_experts, out, in_packed]` weight tensors.

Format specification (OCP FP4 E2M1 + OCP FP8 E4M3FN):
- Packed FP4 data (`U8`): 2 E2M1 nibbles per byte, low nibble (`b & 0x0F`) is
  the even column `2*k` and high nibble (`(b >> 4) & 0x0F`) is the odd column
  `2*k + 1`. E2M1 magnitudes are `[0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]`
  with sign bit in bit 3 (`0x8`).
- Sub-block scales (`F8_E4M3` / `U8`): 1 FP8 E4M3FN byte per 16 input elements
  (`in_features // 16` scales per row). Exponent bias is 7, subnormals scale by
  `2^-9 = 1/512`, max finite magnitude is `448.0`, and `0x7F`/`0xFF` are NaN.
- Outer tensor scale (supports both checkpoint naming conventions):
  1. Thinking Machines / Inkling-2-Mini:
     `outer_scale = amax / outer_scale_denominator`
     where `outer_scale_denominator` defaults to `6.0 * 448.0 = 2688.0`.
  2. Standard NVIDIA ModelOpt / compressed-tensors:
     `outer_scale = weight_scale_2` directly.

Dequantization formula:
    `value[e, r, c] = e2m1(nibble[e, r, c]) * (fp8_e4m3(scale[e, r, c // 16]) * outer_scale[e])`

This module imports only the Python standard library statically. When
`backend="auto"` (default) and `numpy` is installed, `numpy` is imported lazily
at call time for vectorized FP32 dequantization; otherwise the pure-Python
stdlib implementation runs with identical results.

Expected failures raise `Nvfp4Error`.
"""

from __future__ import annotations

import importlib
import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass

from .quantize import BF16_ITEM_BYTES, bf16_u16_to_f32, f32_to_bf16_u16

NVFP4_BLOCK_SIZE = 16
NVFP4_PACKED_BLOCK_BYTES = NVFP4_BLOCK_SIZE // 2  # 8 bytes = 16 nibbles
FP4_E2M1_MAX = 6.0
FP8_E4M3_MAX = 448.0
DEFAULT_OUTER_SCALE_DENOMINATOR = FP4_E2M1_MAX * FP8_E4M3_MAX  # 2688.0

# Accepted safetensors dtypes for FP8 E4M3FN scale tensors and float scalar/vector metadata.
FP8_SCALE_DTYPES = ("F8_E4M3", "U8")
FLOAT_META_DTYPES = ("F32", "BF16", "F16")

# Exact 16-entry FP4 E2M1 lookup table (index 0..7 positive, 8..15 negative).
E2M1_LUT: tuple[float, ...] = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


class SourceFormatError(Exception):
    """A source weight tensor or companion scale/metadata entry is malformed."""


class Nvfp4Error(SourceFormatError):
    """An NVFP4 tensor or companion scale/metadata entry is malformed."""


@dataclass(frozen=True)
class Nvfp4CompanionKeys:
    """Resolved companion tensor names for one NVFP4 weight key."""

    weight_key: str
    scale_key: str
    amax_key: str | None = None
    denom_key: str | None = None
    scale_2_key: str | None = None


def fp8_e4m3_to_f32(byte: int) -> float:
    """Decode one OCP FP8 E4M3FN (`float8_e4m3fn`) byte to Python float."""
    if isinstance(byte, bool) or not isinstance(byte, int) or byte < 0 or byte > 255:
        raise Nvfp4Error(f"FP8 E4M3 byte out of range: {byte!r}")
    sign = -1.0 if (byte & 0x80) else 1.0
    exp = (byte >> 3) & 0x0F
    man = byte & 0x07
    if exp == 15 and man == 7:
        return math.nan
    if exp == 0:
        if man == 0:
            return -0.0 if (byte & 0x80) else 0.0
        return sign * (man / 512.0)
    return sign * (1.0 + man * 0.125) * math.ldexp(1.0, exp - 7)


# Precomputed 256-entry OCP FP8 E4M3FN decode table.
FP8_E4M3_LUT: tuple[float, ...] = tuple(fp8_e4m3_to_f32(i) for i in range(256))


def f32_to_fp8_e4m3(value: float) -> int:
    """Encode a finite float to the nearest OCP FP8 E4M3FN byte (round-to-nearest-even)."""
    if math.isnan(value):
        return 0x7F
    sign_bit = 0x80 if math.copysign(1.0, value) < 0.0 else 0
    aval = abs(float(value))
    if aval == 0.0:
        return sign_bit
    if aval >= FP8_E4M3_MAX:
        return sign_bit | 0x7E

    best_code = 0
    best_dist = float("inf")
    for code in range(0x7F):  # 0..126 are all non-negative finite magnitudes
        cand = FP8_E4M3_LUT[code]
        dist = abs(aval - cand)
        if dist < best_dist or (dist == best_dist and (code & 1) == 0):
            best_dist = dist
            best_code = code
    return sign_bit | best_code


def e2m1_nibble_to_f32(nibble: int) -> float:
    """Decode one 4-bit FP4 E2M1 nibble (0..15) to Python float."""
    if isinstance(nibble, bool) or not isinstance(nibble, int) or nibble < 0 or nibble > 15:
        raise Nvfp4Error(f"FP4 E2M1 nibble out of range: {nibble!r}")
    return E2M1_LUT[nibble]


def f32_to_e2m1_nibble(value: float) -> int:
    """Encode a float to its nearest FP4 E2M1 4-bit nibble (ties to even code)."""
    if math.isnan(value):
        raise Nvfp4Error("cannot encode NaN as FP4 E2M1")
    sign_bit = 0x8 if math.copysign(1.0, value) < 0.0 else 0
    aval = abs(float(value))
    best_code = 0
    best_dist = float("inf")
    for code in range(8):
        cand = E2M1_LUT[code]
        dist = abs(aval - cand)
        if dist < best_dist or (dist == best_dist and (code & 1) == 0):
            best_dist = dist
            best_code = code
    return sign_bit | best_code


def f16_u16_to_f32(u16: int) -> float:
    """Decode one raw IEEE float16 16-bit integer to Python float."""
    return struct.unpack("<e", struct.pack("<H", u16 & 0xFFFF))[0]


def decode_float_metadata(payload: bytes | bytearray | memoryview, dtype: str, name: str) -> tuple[float, ...]:
    """Decode a small `F32`, `BF16`, or `F16` tensor payload to Python floats."""
    if dtype == "F32":
        if len(payload) % 4 != 0:
            raise Nvfp4Error(f"'{name}': F32 payload length {len(payload)} is not divisible by 4")
        return struct.unpack(f"<{len(payload) // 4}f", payload)
    if dtype == "BF16":
        if len(payload) % 2 != 0:
            raise Nvfp4Error(f"'{name}': BF16 payload length {len(payload)} is not divisible by 2")
        u16s = struct.unpack(f"<{len(payload) // 2}H", payload)
        return tuple(bf16_u16_to_f32(u) for u in u16s)
    if dtype == "F16":
        if len(payload) % 2 != 0:
            raise Nvfp4Error(f"'{name}': F16 payload length {len(payload)} is not divisible by 2")
        u16s = struct.unpack(f"<{len(payload) // 2}H", payload)
        return tuple(f16_u16_to_f32(u) for u in u16s)
    raise Nvfp4Error(
        f"'{name}': unsupported NVFP4 metadata dtype '{dtype}'; expected one of {FLOAT_META_DTYPES}"
    )


def resolve_nvfp4_companion_keys(
    weight_key: str, available_keys: Sequence[str] | set[str]
) -> Nvfp4CompanionKeys:
    """Locate NVFP4 companion scale and outer-scale keys for `weight_key`.

    Supports both:
    - Thinking Machines / Inkling-2-Mini naming:
      `<weight_key>_scale`, `<weight_key>_amax`, optional `<weight_key>_outer_scale_denominator`
    - Standard ModelOpt naming:
      `<weight_key>_scale`, `<weight_key>_scale_2`
    """
    key_set = set(available_keys)
    scale_key = f"{weight_key}_scale"
    if scale_key not in key_set:
        raise Nvfp4Error(
            f"NVFP4 weight '{weight_key}' is missing companion scale tensor '{scale_key}'"
        )

    amax_key = f"{weight_key}_amax"
    denom_key = f"{weight_key}_outer_scale_denominator"
    scale_2_key = f"{weight_key}_scale_2"

    has_amax = amax_key in key_set
    has_scale_2 = scale_2_key in key_set
    if has_amax and has_scale_2:
        raise Nvfp4Error(
            f"NVFP4 weight '{weight_key}' provides both '{amax_key}' and '{scale_2_key}'; "
            "expected exactly one outer-scale convention"
        )
    if has_amax:
        return Nvfp4CompanionKeys(
            weight_key=weight_key,
            scale_key=scale_key,
            amax_key=amax_key,
            denom_key=denom_key if denom_key in key_set else None,
            scale_2_key=None,
        )
    if has_scale_2:
        return Nvfp4CompanionKeys(
            weight_key=weight_key,
            scale_key=scale_key,
            amax_key=None,
            denom_key=None,
            scale_2_key=scale_2_key,
        )
    raise Nvfp4Error(
        f"NVFP4 weight '{weight_key}' is missing outer scale metadata: expected "
        f"'{amax_key}' or '{scale_2_key}'"
    )


def compute_outer_scales(
    *,
    num_slices: int,
    outer_scale: float | Sequence[float] | None = None,
    amax: float | Sequence[float] | None = None,
    outer_scale_denominator: float | Sequence[float] | None = None,
    weight_scale_2: float | Sequence[float] | None = None,
) -> tuple[float, ...]:
    """Resolve per-slice outer scale factors of length `num_slices`.

    Exactly one of (`outer_scale`, `amax`, `weight_scale_2`) may be supplied
    (if all are omitted, defaults to `1.0`). For `amax`, computes
    `amax / outer_scale_denominator`, where `outer_scale_denominator` defaults
    to `6.0 * 448.0 = 2688.0`.
    """
    if isinstance(num_slices, bool) or not isinstance(num_slices, int) or num_slices <= 0:
        raise Nvfp4Error(f"num_slices must be positive, got {num_slices!r}")

    provided = sum(x is not None for x in (outer_scale, amax, weight_scale_2))
    if provided > 1:
        raise Nvfp4Error(
            "specify at most one of outer_scale, amax, or weight_scale_2"
        )

    def _broadcast(value: float | Sequence[float], label: str) -> tuple[float, ...]:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            vals = (float(value),)
        else:
            vals = tuple(float(v) for v in value)
        if len(vals) == 1:
            vals = vals * num_slices
        elif len(vals) != num_slices:
            raise Nvfp4Error(
                f"{label} holds {len(vals)} entries, expected 1 or {num_slices}"
            )
        for v in vals:
            if not math.isfinite(v):
                raise Nvfp4Error(f"{label} contains non-finite value {v!r}")
        return vals

    if outer_scale is not None:
        return _broadcast(outer_scale, "outer_scale")
    if weight_scale_2 is not None:
        return _broadcast(weight_scale_2, "weight_scale_2")
    if amax is not None:
        amaxes = _broadcast(amax, "amax")
        denoms = (
            _broadcast(outer_scale_denominator, "outer_scale_denominator")
            if outer_scale_denominator is not None
            else (DEFAULT_OUTER_SCALE_DENOMINATOR,) * num_slices
        )
        out: list[float] = []
        for a, d in zip(amaxes, denoms):
            if d == 0.0:
                raise Nvfp4Error("outer_scale_denominator must be non-zero")
            val = a / d
            if not math.isfinite(val):
                raise Nvfp4Error(
                    f"computed outer_scale {a} / {d} is not finite"
                )
            out.append(val)
        return tuple(out)
    return (1.0,) * num_slices


def _validate_nvfp4_shapes(
    packed_bytes: bytes | bytearray | memoryview,
    scale_bytes: bytes | bytearray | memoryview,
    shape_packed: tuple[int, ...],
) -> tuple[int, int, int]:
    """Validate packed NVFP4 tensor + scale bytes and return `(num_slices, out, in_features)`."""
    if len(shape_packed) == 2:
        num_slices = 1
        out_features, in_packed = shape_packed
    elif len(shape_packed) == 3:
        num_slices, out_features, in_packed = shape_packed
    else:
        raise Nvfp4Error(
            f"NVFP4 packed tensor must be 2D or 3D, got shape {list(shape_packed)}"
        )

    if num_slices <= 0 or out_features < 0 or in_packed <= 0:
        raise Nvfp4Error(f"invalid NVFP4 packed shape {list(shape_packed)}")
    if in_packed % NVFP4_PACKED_BLOCK_BYTES != 0:
        raise Nvfp4Error(
            f"NVFP4 packed input dimension {in_packed} must be divisible by "
            f"{NVFP4_PACKED_BLOCK_BYTES} (16 unpacked elements per sub-block)"
        )

    in_features = in_packed * 2
    expected_packed = num_slices * out_features * in_packed
    expected_scales = num_slices * out_features * (in_features // NVFP4_BLOCK_SIZE)
    if len(packed_bytes) != expected_packed:
        raise Nvfp4Error(
            f"NVFP4 packed payload holds {len(packed_bytes)} bytes, expected "
            f"{expected_packed} for shape {list(shape_packed)}"
        )
    if len(scale_bytes) != expected_scales:
        raise Nvfp4Error(
            f"NVFP4 scale payload holds {len(scale_bytes)} bytes, expected "
            f"{expected_scales} for unpacked shape "
            f"{[num_slices, out_features, in_features] if len(shape_packed) == 3 else [out_features, in_features]}"
        )
    return num_slices, out_features, in_features


def _try_load_numpy(backend: str):
    if backend == "stdlib":
        return None
    if backend not in ("auto", "numpy"):
        raise Nvfp4Error(f"unknown NVFP4 backend '{backend}'")
    try:
        return importlib.import_module("numpy")
    except ImportError:
        if backend == "numpy":
            raise Nvfp4Error(
                "numpy backend requested for NVFP4 dequantization but numpy is not installed"
            ) from None
        return None


def _dequantize_nvfp4_np(
    np,
    packed_bytes: bytes | bytearray | memoryview,
    scale_bytes: bytes | bytearray | memoryview,
    num_slices: int,
    out_features: int,
    in_features: int,
    outer_scales: tuple[float, ...],
):
    """Vectorized FP32 NVFP4 dequantization returning ndarray `[num_slices, out, in]`."""
    in_packed = in_features // 2
    n_blocks = in_features // NVFP4_BLOCK_SIZE

    e2m1_lut = np.asarray(E2M1_LUT, dtype=np.float32)
    e4m3_lut = np.asarray(FP8_E4M3_LUT, dtype=np.float32)

    packed = np.frombuffer(packed_bytes, dtype=np.uint8).reshape(
        num_slices, out_features, in_packed
    )
    scales_u8 = np.frombuffer(scale_bytes, dtype=np.uint8).reshape(
        num_slices, out_features, n_blocks
    )

    lo = e2m1_lut[packed & np.uint8(0x0F)]
    hi = e2m1_lut[(packed >> np.uint8(4)) & np.uint8(0x0F)]
    unpacked = np.empty((num_slices, out_features, in_features), dtype=np.float32)
    unpacked[:, :, 0::2] = lo
    unpacked[:, :, 1::2] = hi

    sub_scales = e4m3_lut[scales_u8]
    if np.isnan(sub_scales).any():
        raise Nvfp4Error("NVFP4 scale tensor contains FP8 E4M3 NaN byte (0x7F/0xFF)")

    outer = np.asarray(outer_scales, dtype=np.float32).reshape(num_slices, 1, 1)
    combined_scale = sub_scales * outer  # [num_slices, out_features, n_blocks]
    return (
        unpacked.reshape(num_slices, out_features, n_blocks, NVFP4_BLOCK_SIZE)
        * combined_scale[:, :, :, None]
    ).reshape(num_slices, out_features, in_features)


def _f32_np_to_bf16_bytes(np, arr) -> bytes:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    rounded = ((u32 + rounding) >> np.uint32(16)).astype(np.uint16)
    nan_val = (
        ((u32 >> np.uint32(16)) | np.uint32(0x0040)) & np.uint32(0xFFFF)
    ).astype(np.uint16)
    u16 = np.where(is_nan, nan_val, rounded)
    return u16.astype("<u2", copy=False).tobytes()


def _to_f32(value: float) -> float:
    """Round a Python float to IEEE 754 binary32 for bit-exact FP32 parity."""
    try:
        return struct.unpack("<f", struct.pack("<f", value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def dequantize_nvfp4_values(
    packed_bytes: bytes | bytearray | memoryview,
    scale_bytes: bytes | bytearray | memoryview,
    shape_packed: tuple[int, ...],
    *,
    outer_scale: float | Sequence[float] | None = None,
    amax: float | Sequence[float] | None = None,
    outer_scale_denominator: float | Sequence[float] | None = None,
    weight_scale_2: float | Sequence[float] | None = None,
    backend: str = "auto",
) -> list[float]:
    """Dequantize an NVFP4 2D or 3D tensor to a flat row-major list of floats."""
    num_slices, out_features, in_features = _validate_nvfp4_shapes(
        packed_bytes, scale_bytes, shape_packed
    )
    outer_scales = compute_outer_scales(
        num_slices=num_slices,
        outer_scale=outer_scale,
        amax=amax,
        outer_scale_denominator=outer_scale_denominator,
        weight_scale_2=weight_scale_2,
    )
    if out_features == 0:
        return []

    np = _try_load_numpy(backend)
    if np is not None:
        arr = _dequantize_nvfp4_np(
            np,
            packed_bytes,
            scale_bytes,
            num_slices,
            out_features,
            in_features,
            outer_scales,
        )
        return arr.reshape(-1).tolist()

    in_packed = in_features // 2
    n_blocks = in_features // NVFP4_BLOCK_SIZE
    e2m1 = E2M1_LUT
    e4m3 = FP8_E4M3_LUT
    p_mv = memoryview(packed_bytes)
    s_mv = memoryview(scale_bytes)

    out: list[float] = []
    for s_idx in range(num_slices):
        o_scale = _to_f32(outer_scales[s_idx])
        p_slice_base = s_idx * out_features * in_packed
        s_slice_base = s_idx * out_features * n_blocks
        for row in range(out_features):
            p_row_base = p_slice_base + row * in_packed
            s_row_base = s_slice_base + row * n_blocks
            for blk in range(n_blocks):
                sb = s_mv[s_row_base + blk]
                sub_scale = e4m3[sb]
                if math.isnan(sub_scale):
                    raise Nvfp4Error(
                        "NVFP4 scale tensor contains FP8 E4M3 NaN byte (0x7F/0xFF)"
                    )
                scale = _to_f32(sub_scale * o_scale)
                p_blk_base = p_row_base + blk * NVFP4_PACKED_BLOCK_BYTES
                for k in range(NVFP4_PACKED_BLOCK_BYTES):
                    byte = p_mv[p_blk_base + k]
                    out.append(_to_f32(e2m1[byte & 0x0F] * scale))
                    out.append(_to_f32(e2m1[(byte >> 4) & 0x0F] * scale))
    return out


def dequantize_nvfp4_to_f32(
    packed_bytes: bytes | bytearray | memoryview,
    scale_bytes: bytes | bytearray | memoryview,
    shape_packed: tuple[int, ...],
    *,
    outer_scale: float | Sequence[float] | None = None,
    amax: float | Sequence[float] | None = None,
    outer_scale_denominator: float | Sequence[float] | None = None,
    weight_scale_2: float | Sequence[float] | None = None,
    backend: str = "auto",
) -> bytes:
    """Dequantize an NVFP4 2D or 3D tensor to little-endian `F32` bytes."""
    num_slices, out_features, in_features = _validate_nvfp4_shapes(
        packed_bytes, scale_bytes, shape_packed
    )
    outer_scales = compute_outer_scales(
        num_slices=num_slices,
        outer_scale=outer_scale,
        amax=amax,
        outer_scale_denominator=outer_scale_denominator,
        weight_scale_2=weight_scale_2,
    )
    if out_features == 0:
        return b""

    np = _try_load_numpy(backend)
    if np is not None:
        arr = _dequantize_nvfp4_np(
            np,
            packed_bytes,
            scale_bytes,
            num_slices,
            out_features,
            in_features,
            outer_scales,
        )
        return arr.astype("<f4", copy=False).tobytes()

    vals = dequantize_nvfp4_values(
        packed_bytes,
        scale_bytes,
        shape_packed,
        outer_scale=outer_scales,
        backend="stdlib",
    )
    return struct.pack(f"<{len(vals)}f", *vals)


def dequantize_nvfp4_to_bf16(
    packed_bytes: bytes | bytearray | memoryview,
    scale_bytes: bytes | bytearray | memoryview,
    shape_packed: tuple[int, ...],
    *,
    outer_scale: float | Sequence[float] | None = None,
    amax: float | Sequence[float] | None = None,
    outer_scale_denominator: float | Sequence[float] | None = None,
    weight_scale_2: float | Sequence[float] | None = None,
    backend: str = "auto",
) -> bytes:
    """Dequantize an NVFP4 2D or 3D tensor to little-endian `BF16` bytes."""
    num_slices, out_features, in_features = _validate_nvfp4_shapes(
        packed_bytes, scale_bytes, shape_packed
    )
    outer_scales = compute_outer_scales(
        num_slices=num_slices,
        outer_scale=outer_scale,
        amax=amax,
        outer_scale_denominator=outer_scale_denominator,
        weight_scale_2=weight_scale_2,
    )
    if out_features == 0:
        return b""

    np = _try_load_numpy(backend)
    if np is not None:
        arr = _dequantize_nvfp4_np(
            np,
            packed_bytes,
            scale_bytes,
            num_slices,
            out_features,
            in_features,
            outer_scales,
        )
        out_bytes = _f32_np_to_bf16_bytes(np, arr)
    else:
        vals = dequantize_nvfp4_values(
            packed_bytes,
            scale_bytes,
            shape_packed,
            outer_scale=outer_scales,
            backend="stdlib",
        )
        out_bytes = struct.pack(
            f"<{len(vals)}H", *(f32_to_bf16_u16(v) for v in vals)
        )

    expected = num_slices * out_features * in_features * BF16_ITEM_BYTES
    if len(out_bytes) != expected:  # pragma: no cover - defensive invariant
        raise Nvfp4Error(
            f"dequantized BF16 payload has {len(out_bytes)} bytes, expected {expected}"
        )
    return out_bytes


def encode_nvfp4(
    values: Sequence[float],
    shape: tuple[int, ...],
    *,
    outer_scale_denominator: float = DEFAULT_OUTER_SCALE_DENOMINATOR,
) -> tuple[bytes, bytes, tuple[float, ...]]:
    """Quantize a flat row-major 2D or 3D float sequence to NVFP4.

    Returns `(packed_bytes, scale_bytes, amaxes)` where `amaxes` has length `1`
    for 2D tensors or `num_experts` for 3D tensors, suitable for round-trip
    verification and synthetic fixture generation.
    """
    if len(shape) == 2:
        num_slices = 1
        out_features, in_features = shape
    elif len(shape) == 3:
        num_slices, out_features, in_features = shape
    else:
        raise Nvfp4Error(f"NVFP4 encode shape must be 2D or 3D, got {list(shape)}")
    if num_slices <= 0 or out_features < 0 or in_features <= 0:
        raise Nvfp4Error(f"invalid NVFP4 encode shape {list(shape)}")
    if in_features % NVFP4_BLOCK_SIZE != 0:
        raise Nvfp4Error(
            f"input dimension {in_features} must be divisible by {NVFP4_BLOCK_SIZE}"
        )
    total = num_slices * out_features * in_features
    if len(values) != total:
        raise Nvfp4Error(
            f"values holds {len(values)} elements, expected {total} for shape {list(shape)}"
        )
    if not math.isfinite(outer_scale_denominator) or outer_scale_denominator <= 0.0:
        raise Nvfp4Error(
            f"outer_scale_denominator must be finite and positive, got {outer_scale_denominator!r}"
        )

    n_blocks = in_features // NVFP4_BLOCK_SIZE
    packed_out = bytearray()
    scales_out = bytearray()
    amaxes: list[float] = []

    slice_stride = out_features * in_features
    for s_idx in range(num_slices):
        slice_vals = values[s_idx * slice_stride : (s_idx + 1) * slice_stride]
        tensor_amax = max((abs(float(v)) for v in slice_vals), default=0.0)
        amaxes.append(tensor_amax)
        outer = tensor_amax / outer_scale_denominator if tensor_amax > 0.0 else 1.0

        for row in range(out_features):
            row_start = row * in_features
            for blk in range(n_blocks):
                blk_vals = slice_vals[
                    row_start + blk * NVFP4_BLOCK_SIZE : row_start + (blk + 1) * NVFP4_BLOCK_SIZE
                ]
                blk_amax = max(abs(float(v)) for v in blk_vals)
                if blk_amax == 0.0 or outer == 0.0:
                    s_byte = 0
                    eff_scale = 0.0
                else:
                    target_sub_scale = (blk_amax / FP4_E2M1_MAX) / outer
                    s_byte = f32_to_fp8_e4m3(target_sub_scale)
                    sub_scale = FP8_E4M3_LUT[s_byte]
                    eff_scale = sub_scale * outer
                scales_out.append(s_byte)
                for k in range(0, NVFP4_BLOCK_SIZE, 2):
                    if eff_scale == 0.0:
                        q0 = 0
                        q1 = 0
                    else:
                        q0 = f32_to_e2m1_nibble(float(blk_vals[k]) / eff_scale)
                        q1 = f32_to_e2m1_nibble(float(blk_vals[k + 1]) / eff_scale)
                    packed_out.append(q0 | (q1 << 4))

    return bytes(packed_out), bytes(scales_out), tuple(amaxes)
