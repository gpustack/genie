"""Universal source weight codec layer for `tools/convert`.

Decodes standard Hugging Face safetensors source formats to bounded row-block
`F32` or `BF16` payloads for MLX affine group-64 quantization (`Q4/Q5/Q6/Q8`)
or BF16 promotion:

- Dense formats: `BF16`, `F16` (`FP16`), `F32` (`FP32`)
- `FP8` (`F8_E4M3` / `F8_E4M3FN`):
  - Fine-grained 2D block-wise (`weight_scale_inv`, default `[128, 128]` or
    `quantization_config.weight_block_size`, supporting non-multiple tail blocks)
  - Per-channel / row-wise (`weight_scale` / `weight_scale_inv`)
  - Per-tensor (`weight_scale` / `weight_scale_inv`)
- `NVFP4`: ModelOpt / Thinking Machines E2M1 + per-16 E4M3FN + outer scale
- `MXFP4`: OCP Microscaling FP4 (packed E2M1 nibbles + per-32 `U8` `UE8M0`)
- `MXFP8`: OCP Microscaling FP8 (E4M3FN bytes + per-32 `U8` `UE8M0`)

This module imports only the Python standard library statically (passing
`LightLaneIsolationTest`). When `backend="auto"` (default) and `numpy` is
installed, `numpy` is imported lazily at call time for vectorized decoding;
otherwise the pure-Python stdlib implementation runs with bit-exact parity.

Expected failures raise `SourceFormatError` (or its subclass `Nvfp4Error` for
NVFP4-specific errors).
"""

from __future__ import annotations

import importlib
import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .nvfp4 import (
    DEFAULT_OUTER_SCALE_DENOMINATOR,
    E2M1_LUT,
    FLOAT_META_DTYPES,
    FP4_E2M1_MAX,
    FP8_E4M3_LUT,
    FP8_E4M3_MAX,
    FP8_SCALE_DTYPES,
    NVFP4_BLOCK_SIZE,
    NVFP4_PACKED_BLOCK_BYTES,
    Nvfp4Error,
    SourceFormatError,
    _f32_np_to_bf16_bytes,
    _to_f32,
    compute_outer_scales,
    decode_float_metadata,
    dequantize_nvfp4_to_bf16,
    dequantize_nvfp4_to_f32,
    dequantize_nvfp4_values,
    e2m1_nibble_to_f32,
    encode_nvfp4,
    f16_u16_to_f32,
    f32_to_e2m1_nibble,
    f32_to_fp8_e4m3,
    fp8_e4m3_to_f32,
    resolve_nvfp4_companion_keys,
)
from .quantize import BF16_ITEM_BYTES, bf16_u16_to_f32, f32_to_bf16_u16
from .reader import HeaderEntry, SourceHeader, read_payload, read_payload_range

SUPPORTED_SOURCE_FORMATS = (
    "bf16",
    "f16",
    "f32",
    "fp8",
    "nvfp4",
    "mxfp4",
    "mxfp8",
)
ENCODED_SOURCE_FORMATS = ("fp8", "nvfp4", "mxfp4", "mxfp8")

FP8_DATA_DTYPES = ("F8_E4M3", "F8_E4M3FN")
UE8M0_SCALE_DTYPES = ("U8", "F8_E8M0")
DENSE_SOURCE_DTYPES = ("BF16", "F16", "F32")

DEFAULT_FP8_BLOCK_SIZE = (128, 128)
MXFP_BLOCK_SIZE = 32
MXFP4_PACKED_BLOCK_BYTES = MXFP_BLOCK_SIZE // 2  # 16 bytes = 32 nibbles

F16_ITEM_BYTES = 2
F32_ITEM_BYTES = 4

# Companion tensor suffixes that may be attached to FP8 / NVFP4 / MXFP4 / MXFP8 weights.
_COMPANION_SUFFIXES = (
    "_scale_inv",
    ".scale_inv",
    "_scale",
    ".scale",
    "_scales",
    ".scales",
    "_amax",
    "_outer_scale_denominator",
    "_scale_2",
    "_input_scale",
    ".input_scale",
    ".activation_scale",
)


def ue8m0_to_f32(byte: int) -> float:
    """Decode one OCP `UE8M0` exponent-only scale byte (0..255).

    Values `0..254` map to exact `2^(e - 127)` (including `e = 0 -> 2^-127`,
    which is an exact IEEE binary32 subnormal, `e = 127 -> 1.0`, and
    `e = 254 -> 2^127`). `e = 255` represents `NaN`.
    """
    if isinstance(byte, bool) or not isinstance(byte, int) or byte < 0 or byte > 255:
        raise SourceFormatError(f"UE8M0 byte out of range: {byte!r}")
    if byte == 255:
        return math.nan
    return math.ldexp(1.0, byte - 127)


# Precomputed 256-entry OCP UE8M0 decode table.
UE8M0_LUT: tuple[float, ...] = tuple(ue8m0_to_f32(i) for i in range(256))


def f32_to_ue8m0(value: float) -> int:
    """Encode a non-negative finite scale to the smallest `UE8M0` >= `value`."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SourceFormatError(f"UE8M0 scale must be numeric, got {value!r}")
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise SourceFormatError(
            f"UE8M0 scale must be finite and non-negative, got {value!r}"
        )
    if val == 0.0:
        return 0
    exp = math.ceil(math.log2(val))
    code = exp + 127
    if code < 0:
        return 0
    if code > 254:
        return 254
    return code


def canonical_weight_key(key: str) -> str:
    """Map `.blocks` / `_blocks` MXFP4 weight names to `.weight` / `_weight`."""
    if key.endswith(".blocks"):
        return key[: -len(".blocks")] + ".weight"
    if key.endswith("_blocks"):
        return key[: -len("_blocks")] + "_weight"
    return key


def _try_load_numpy(backend: str):
    if backend == "stdlib":
        return None
    if backend not in ("auto", "numpy"):
        raise SourceFormatError(f"unknown source format backend '{backend}'")
    try:
        return importlib.import_module("numpy")
    except ImportError:
        if backend == "numpy":
            raise SourceFormatError(
                "numpy backend requested for source weight decoding but numpy is not installed"
            ) from None
        return None


def _f32_bytes_from_list(vals: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vals)}f", *vals)


def _bf16_bytes_from_list(vals: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vals)}H", *(f32_to_bf16_u16(v) for v in vals))


def _decode_float_scale_tensor(
    payload: bytes | bytearray | memoryview, dtype: str, name: str
) -> tuple[float, ...]:
    """Decode `F32`, `BF16`, or `F16` FP8 scale payload and reject non-finite entries."""
    try:
        vals = decode_float_metadata(payload, dtype, name)
    except Nvfp4Error as exc:
        raise SourceFormatError(str(exc)) from None
    for v in vals:
        if not math.isfinite(v):
            raise SourceFormatError(
                f"'{name}': FP8 scale tensor contains non-finite value {v!r}"
            )
    return vals


def _float_dtype_item_bytes(dtype: str, name: str) -> int:
    if dtype == "F32":
        return 4
    if dtype in ("BF16", "F16"):
        return 2
    raise SourceFormatError(
        f"'{name}': unsupported FP8 scale dtype '{dtype}'; expected one of {FLOAT_META_DTYPES}"
    )


# ---------------------------------------------------------------------------
# Dense FP16 / FP32 decoders (exact IEEE-754 + RNE BF16)
# ---------------------------------------------------------------------------


def decode_f16_to_f32(
    payload: bytes | bytearray | memoryview,
    *,
    backend: str = "auto",
) -> bytes:
    """Decode little-endian `F16` bytes to exact little-endian `F32` bytes."""
    if len(payload) % F16_ITEM_BYTES != 0:
        raise SourceFormatError(
            f"F16 payload length {len(payload)} is not divisible by {F16_ITEM_BYTES}"
        )
    if not payload:
        return b""
    np = _try_load_numpy(backend)
    if np is not None:
        arr = np.frombuffer(payload, dtype="<f2").astype(np.float32)
        if not np.isfinite(arr).all():
            raise SourceFormatError(
                "F16 source tensor contains non-finite value (NaN or Inf)"
            )
        return arr.astype("<f4", copy=False).tobytes()

    count = len(payload) // F16_ITEM_BYTES
    vals = struct.unpack(f"<{count}e", payload)
    for v in vals:
        if not math.isfinite(v):
            raise SourceFormatError(
                "F16 source tensor contains non-finite value (NaN or Inf)"
            )
    return struct.pack(f"<{count}f", *vals)


def decode_f16_to_bf16(
    payload: bytes | bytearray | memoryview,
    *,
    backend: str = "auto",
) -> bytes:
    """Convert little-endian `F16` bytes to `BF16` via exact `F16 -> F32 -> BF16` RNE."""
    if len(payload) % F16_ITEM_BYTES != 0:
        raise SourceFormatError(
            f"F16 payload length {len(payload)} is not divisible by {F16_ITEM_BYTES}"
        )
    if not payload:
        return b""
    np = _try_load_numpy(backend)
    if np is not None:
        arr = np.frombuffer(payload, dtype="<f2").astype(np.float32)
        if not np.isfinite(arr).all():
            raise SourceFormatError(
                "F16 source tensor contains non-finite value (NaN or Inf)"
            )
        return _f32_np_to_bf16_bytes(np, arr)

    count = len(payload) // F16_ITEM_BYTES
    vals = struct.unpack(f"<{count}e", payload)
    for v in vals:
        if not math.isfinite(v):
            raise SourceFormatError(
                "F16 source tensor contains non-finite value (NaN or Inf)"
            )
    return _bf16_bytes_from_list(vals)


def decode_f32_to_f32(
    payload: bytes | bytearray | memoryview,
    *,
    backend: str = "auto",
) -> bytes:
    """Validate finite little-endian `F32` bytes and return canonical `<f4` bytes."""
    if len(payload) % F32_ITEM_BYTES != 0:
        raise SourceFormatError(
            f"F32 payload length {len(payload)} is not divisible by {F32_ITEM_BYTES}"
        )
    if not payload:
        return b""
    np = _try_load_numpy(backend)
    if np is not None:
        arr = np.frombuffer(payload, dtype="<f4")
        if not np.isfinite(arr).all():
            raise SourceFormatError(
                "F32 source tensor contains non-finite value (NaN or Inf)"
            )
        return bytes(payload)

    count = len(payload) // F32_ITEM_BYTES
    vals = struct.unpack(f"<{count}f", payload)
    for v in vals:
        if not math.isfinite(v):
            raise SourceFormatError(
                "F32 source tensor contains non-finite value (NaN or Inf)"
            )
    return bytes(payload)


def decode_f32_to_bf16(
    payload: bytes | bytearray | memoryview,
    *,
    backend: str = "auto",
) -> bytes:
    """Convert little-endian `F32` bytes to `BF16` using exact IEEE-754 RNE."""
    if len(payload) % F32_ITEM_BYTES != 0:
        raise SourceFormatError(
            f"F32 payload length {len(payload)} is not divisible by {F32_ITEM_BYTES}"
        )
    if not payload:
        return b""
    np = _try_load_numpy(backend)
    if np is not None:
        arr = np.frombuffer(payload, dtype="<f4")
        if not np.isfinite(arr).all():
            raise SourceFormatError(
                "F32 source tensor contains non-finite value (NaN or Inf)"
            )
        return _f32_np_to_bf16_bytes(np, arr)

    count = len(payload) // F32_ITEM_BYTES
    vals = struct.unpack(f"<{count}f", payload)
    for v in vals:
        if not math.isfinite(v):
            raise SourceFormatError(
                "F32 source tensor contains non-finite value (NaN or Inf)"
            )
    return _bf16_bytes_from_list(vals)


# ---------------------------------------------------------------------------
# FP8 (E4M3FN) block-wise / per-channel / per-tensor dequantizer
# ---------------------------------------------------------------------------


def _validate_fp8_shape(shape: tuple[int, ...]) -> tuple[int, int, int]:
    if len(shape) == 2:
        num_slices = 1
        out_features, in_features = shape
    elif len(shape) == 3:
        num_slices, out_features, in_features = shape
    else:
        raise SourceFormatError(
            f"FP8 tensor must be 2D or 3D, got shape {list(shape)}"
        )
    if num_slices <= 0 or out_features < 0 or in_features <= 0:
        raise SourceFormatError(f"invalid FP8 shape {list(shape)}")
    return num_slices, out_features, in_features


def resolve_fp8_scale_mode(
    weight_shape: tuple[int, ...],
    scale_shape: tuple[int, ...],
    *,
    block_size: tuple[int, int] | None = None,
    weight_key: str = "<fp8>",
    scale_key: str = "<scale>",
    prefer_block: bool = False,
) -> tuple[str, tuple[int, int] | None]:
    """Classify an FP8 scale tensor shape into `'block'`, `'channel'`, or `'tensor'`.

    Returns `(mode, block_size_or_none)` or raises `SourceFormatError`.
    """
    num_slices, out_features, in_features = _validate_fp8_shape(weight_shape)
    ndim = len(weight_shape)

    bh, bw = DEFAULT_FP8_BLOCK_SIZE if block_size is None else block_size
    if (
        isinstance(bh, bool)
        or isinstance(bw, bool)
        or not isinstance(bh, int)
        or not isinstance(bw, int)
        or bh <= 0
        or bw <= 0
    ):
        raise SourceFormatError(
            f"'{weight_key}': invalid FP8 weight_block_size {block_size!r}"
        )

    expected_block_rows = math.ceil(out_features / bh)
    expected_block_cols = math.ceil(in_features / bw)
    block_shape = (
        (expected_block_rows, expected_block_cols)
        if ndim == 2
        else (num_slices, expected_block_rows, expected_block_cols)
    )

    if ndim == 2:
        tensor_shapes = ((), (1,), (1, 1))
        channel_shapes = ((out_features,), (out_features, 1))
    else:
        tensor_shapes = (
            (),
            (1,),
            (1, 1, 1),
            (num_slices,),
            (num_slices, 1),
            (num_slices, 1, 1),
        )
        channel_shapes = (
            (num_slices, out_features),
            (num_slices, out_features, 1),
        )

    if prefer_block and scale_shape == block_shape:
        return "block", (bh, bw)
    if scale_shape in tensor_shapes:
        return "tensor", None
    if scale_shape in channel_shapes:
        return "channel", None
    if scale_shape == block_shape:
        return "block", (bh, bw)

    raise SourceFormatError(
        f"FP8 scale tensor '{scale_key}' has shape {list(scale_shape)}, incompatible with "
        f"weight '{weight_key}' shape {list(weight_shape)} (expected block-wise "
        f"{list(block_shape)} for block_size={[bh, bw]}, per-channel "
        f"{[list(s) for s in channel_shapes]}, or per-tensor "
        f"{[list(s) for s in tensor_shapes]})"
    )


def _dequantize_fp8_rows_np(
    np,
    fp8_bytes: bytes | bytearray | memoryview,
    rows: int,
    in_features: int,
    *,
    scale_mode: str,
    scales: Sequence[float],
    block_size: tuple[int, int] | None = None,
    row_offset: int = 0,
    scale_row_offset: int = 0,
):
    e4m3_lut = np.asarray(FP8_E4M3_LUT, dtype=np.float32)
    raw = np.frombuffer(fp8_bytes, dtype=np.uint8).reshape(rows, in_features)
    vals = e4m3_lut[raw]
    if np.isnan(vals).any():
        raise SourceFormatError(
            "FP8 weight tensor contains E4M3FN NaN byte (0x7F/0xFF)"
        )

    if scale_mode == "tensor":
        s_val = np.float32(scales[0])
        out = vals * s_val
    elif scale_mode == "channel":
        s_arr = np.asarray(scales, dtype=np.float32).reshape(rows, 1)
        out = vals * s_arr
    elif scale_mode == "block":
        assert block_size is not None
        bh, bw = block_size
        scale_cols = math.ceil(in_features / bw)
        s_rows = len(scales) // scale_cols
        s_arr = np.asarray(scales, dtype=np.float32).reshape(s_rows, scale_cols)
        r_idx = (np.arange(row_offset, row_offset + rows, dtype=np.int64) // bh) - scale_row_offset
        c_idx = np.arange(in_features, dtype=np.int64) // bw
        eff_scale = s_arr[r_idx[:, None], c_idx[None, :]]
        out = vals * eff_scale
    else:
        raise SourceFormatError(f"unknown FP8 scale mode '{scale_mode}'")

    if not np.isfinite(out).all():
        raise SourceFormatError("dequantized FP8 tensor produced non-finite value")
    return out


def _dequantize_fp8_rows_stdlib(
    fp8_bytes: bytes | bytearray | memoryview,
    rows: int,
    in_features: int,
    *,
    scale_mode: str,
    scales: Sequence[float],
    block_size: tuple[int, int] | None = None,
    row_offset: int = 0,
    scale_row_offset: int = 0,
) -> list[float]:
    e4m3 = FP8_E4M3_LUT
    mv = memoryview(fp8_bytes)
    out: list[float] = []

    if scale_mode == "tensor":
        s_val = _to_f32(scales[0])
        for byte in mv:
            w = e4m3[byte]
            if math.isnan(w):
                raise SourceFormatError(
                    "FP8 weight tensor contains E4M3FN NaN byte (0x7F/0xFF)"
                )
            v = _to_f32(w * s_val)
            if not math.isfinite(v):
                raise SourceFormatError("dequantized FP8 tensor produced non-finite value")
            out.append(v)
        return out

    if scale_mode == "channel":
        for r in range(rows):
            s_val = _to_f32(scales[r])
            base = r * in_features
            for c in range(in_features):
                w = e4m3[mv[base + c]]
                if math.isnan(w):
                    raise SourceFormatError(
                        "FP8 weight tensor contains E4M3FN NaN byte (0x7F/0xFF)"
                    )
                v = _to_f32(w * s_val)
                if not math.isfinite(v):
                    raise SourceFormatError(
                        "dequantized FP8 tensor produced non-finite value"
                    )
                out.append(v)
        return out

    if scale_mode == "block":
        assert block_size is not None
        bh, bw = block_size
        scale_cols = math.ceil(in_features / bw)
        s_f32 = [_to_f32(v) for v in scales]
        for r in range(rows):
            sr = ((row_offset + r) // bh) - scale_row_offset
            s_row_base = sr * scale_cols
            base = r * in_features
            for c in range(in_features):
                w = e4m3[mv[base + c]]
                if math.isnan(w):
                    raise SourceFormatError(
                        "FP8 weight tensor contains E4M3FN NaN byte (0x7F/0xFF)"
                    )
                v = _to_f32(w * s_f32[s_row_base + (c // bw)])
                if not math.isfinite(v):
                    raise SourceFormatError(
                        "dequantized FP8 tensor produced non-finite value"
                    )
                out.append(v)
        return out

    raise SourceFormatError(f"unknown FP8 scale mode '{scale_mode}'")


def dequantize_fp8_values(
    fp8_bytes: bytes | bytearray | memoryview,
    scales: Sequence[float],
    shape: tuple[int, ...],
    *,
    scale_shape: tuple[int, ...] | None = None,
    block_size: tuple[int, int] | None = None,
    backend: str = "auto",
) -> list[float]:
    """Dequantize a 2D or 3D FP8 E4M3FN tensor to a flat row-major float list."""
    num_slices, out_features, in_features = _validate_fp8_shape(shape)
    expected_bytes = num_slices * out_features * in_features
    if len(fp8_bytes) != expected_bytes:
        raise SourceFormatError(
            f"FP8 payload holds {len(fp8_bytes)} bytes, expected {expected_bytes} "
            f"for shape {list(shape)}"
        )
    if scale_shape is None:
        scale_shape = (len(scales),)
    expected_scales = 1
    for d in scale_shape:
        expected_scales *= d
    if len(scales) != expected_scales:
        raise SourceFormatError(
            f"FP8 scales hold {len(scales)} entries, expected {expected_scales} "
            f"for scale_shape {list(scale_shape)}"
        )
    for v in scales:
        if not math.isfinite(float(v)):
            raise SourceFormatError(f"FP8 scale contains non-finite value {v!r}")

    scale_mode, resolved_bs = resolve_fp8_scale_mode(
        shape,
        scale_shape,
        block_size=block_size,
        prefer_block=block_size is not None,
    )
    if out_features == 0:
        return []

    np = _try_load_numpy(backend)
    slice_bytes = out_features * in_features
    mv = memoryview(fp8_bytes)
    out: list[float] = []

    if scale_mode == "tensor":
        per_slice = (
            [float(scales[0])] * num_slices
            if len(scales) == 1
            else [float(scales[i]) for i in range(num_slices)]
        )
    elif scale_mode == "channel":
        scales_per_slice = out_features
    else:
        assert resolved_bs is not None
        scales_per_slice = math.ceil(out_features / resolved_bs[0]) * math.ceil(
            in_features / resolved_bs[1]
        )

    for s_idx in range(num_slices):
        chunk = mv[s_idx * slice_bytes : (s_idx + 1) * slice_bytes]
        if scale_mode == "tensor":
            s_slice: Sequence[float] = (per_slice[s_idx],)
        else:
            s_slice = scales[s_idx * scales_per_slice : (s_idx + 1) * scales_per_slice]

        if np is not None:
            arr = _dequantize_fp8_rows_np(
                np,
                chunk,
                out_features,
                in_features,
                scale_mode=scale_mode,
                scales=s_slice,
                block_size=resolved_bs,
            )
            out.extend(arr.reshape(-1).tolist())
        else:
            out.extend(
                _dequantize_fp8_rows_stdlib(
                    chunk,
                    out_features,
                    in_features,
                    scale_mode=scale_mode,
                    scales=s_slice,
                    block_size=resolved_bs,
                )
            )
    return out


def dequantize_fp8_to_f32(
    fp8_bytes: bytes | bytearray | memoryview,
    scales: Sequence[float],
    shape: tuple[int, ...],
    *,
    scale_shape: tuple[int, ...] | None = None,
    block_size: tuple[int, int] | None = None,
    backend: str = "auto",
) -> bytes:
    """Dequantize a 2D or 3D FP8 E4M3FN tensor to little-endian `F32` bytes."""
    vals = dequantize_fp8_values(
        fp8_bytes,
        scales,
        shape,
        scale_shape=scale_shape,
        block_size=block_size,
        backend=backend,
    )
    return _f32_bytes_from_list(vals)


def dequantize_fp8_to_bf16(
    fp8_bytes: bytes | bytearray | memoryview,
    scales: Sequence[float],
    shape: tuple[int, ...],
    *,
    scale_shape: tuple[int, ...] | None = None,
    block_size: tuple[int, int] | None = None,
    backend: str = "auto",
) -> bytes:
    """Dequantize a 2D or 3D FP8 E4M3FN tensor to little-endian `BF16` bytes."""
    vals = dequantize_fp8_values(
        fp8_bytes,
        scales,
        shape,
        scale_shape=scale_shape,
        block_size=block_size,
        backend=backend,
    )
    return _bf16_bytes_from_list(vals)


def encode_fp8_blockwise(
    values: Sequence[float],
    shape: tuple[int, ...],
    *,
    block_size: tuple[int, int] = DEFAULT_FP8_BLOCK_SIZE,
) -> tuple[bytes, tuple[float, ...], tuple[int, ...]]:
    """Quantize a 2D or 3D float sequence to FP8 E4M3FN + 2D block-wise `scale_inv`.

    Returns `(fp8_bytes, scale_inv_values, scale_shape)`.
    """
    num_slices, out_features, in_features = _validate_fp8_shape(shape)
    total = num_slices * out_features * in_features
    if len(values) != total:
        raise SourceFormatError(
            f"values holds {len(values)} elements, expected {total} for shape {list(shape)}"
        )
    bh, bw = block_size
    if bh <= 0 or bw <= 0:
        raise SourceFormatError(f"invalid FP8 block_size {block_size!r}")

    sb_rows = math.ceil(out_features / bh)
    sb_cols = math.ceil(in_features / bw)
    scale_shape = (
        (sb_rows, sb_cols) if len(shape) == 2 else (num_slices, sb_rows, sb_cols)
    )

    fp8_out = bytearray(total)
    scales_out: list[float] = []
    slice_stride = out_features * in_features

    for s_idx in range(num_slices):
        s_base = s_idx * slice_stride
        slice_scales = [1.0] * (sb_rows * sb_cols)
        for br in range(sb_rows):
            r0 = br * bh
            r1 = min(out_features, r0 + bh)
            for bc in range(sb_cols):
                c0 = bc * bw
                c1 = min(in_features, c0 + bw)
                amax = 0.0
                for r in range(r0, r1):
                    row_base = s_base + r * in_features
                    for c in range(c0, c1):
                        av = abs(float(values[row_base + c]))
                        if av > amax:
                            amax = av
                scale_inv = (amax / FP8_E4M3_MAX) if amax > 0.0 else 1.0
                scale_inv_f32 = _to_f32(scale_inv)
                slice_scales[br * sb_cols + bc] = scale_inv_f32
                for r in range(r0, r1):
                    row_base = s_base + r * in_features
                    for c in range(c0, c1):
                        q_val = (
                            float(values[row_base + c]) / scale_inv_f32
                            if amax > 0.0
                            else 0.0
                        )
                        fp8_out[row_base + c] = f32_to_fp8_e4m3(q_val)
        scales_out.extend(slice_scales)

    return bytes(fp8_out), tuple(scales_out), scale_shape


# ---------------------------------------------------------------------------
# MXFP4 (OCP E2M1 + UE8M0 per-32)
# ---------------------------------------------------------------------------


def _validate_mxfp4_shapes(
    packed_bytes: bytes | bytearray | memoryview,
    scale_bytes: bytes | bytearray | memoryview,
    shape_packed: tuple[int, ...],
) -> tuple[int, int, int]:
    if len(shape_packed) == 2:
        num_slices = 1
        out_features, in_packed = shape_packed
    elif len(shape_packed) == 3:
        num_slices, out_features, in_packed = shape_packed
    else:
        raise SourceFormatError(
            f"MXFP4 packed tensor must be 2D or 3D, got shape {list(shape_packed)}"
        )
    if num_slices <= 0 or out_features < 0 or in_packed <= 0:
        raise SourceFormatError(f"invalid MXFP4 packed shape {list(shape_packed)}")
    if in_packed % MXFP4_PACKED_BLOCK_BYTES != 0:
        raise SourceFormatError(
            f"MXFP4 packed input dimension {in_packed} must be divisible by "
            f"{MXFP4_PACKED_BLOCK_BYTES} ({MXFP_BLOCK_SIZE} unpacked elements per block)"
        )
    in_features = in_packed * 2
    expected_packed = num_slices * out_features * in_packed
    expected_scales = num_slices * out_features * (in_features // MXFP_BLOCK_SIZE)
    if len(packed_bytes) != expected_packed:
        raise SourceFormatError(
            f"MXFP4 packed payload holds {len(packed_bytes)} bytes, expected "
            f"{expected_packed} for shape {list(shape_packed)}"
        )
    if len(scale_bytes) != expected_scales:
        raise SourceFormatError(
            f"MXFP4 scale payload holds {len(scale_bytes)} bytes, expected "
            f"{expected_scales} for unpacked width {in_features}"
        )
    return num_slices, out_features, in_features


def _dequantize_mxfp4_np(
    np,
    packed_bytes: bytes | bytearray | memoryview,
    scale_bytes: bytes | bytearray | memoryview,
    num_slices: int,
    out_features: int,
    in_features: int,
):
    in_packed = in_features // 2
    n_blocks = in_features // MXFP_BLOCK_SIZE

    e2m1_lut = np.asarray(E2M1_LUT, dtype=np.float32)
    ue8m0_lut = np.asarray(UE8M0_LUT, dtype=np.float32)

    packed = np.frombuffer(packed_bytes, dtype=np.uint8).reshape(
        num_slices, out_features, in_packed
    )
    scales_u8 = np.frombuffer(scale_bytes, dtype=np.uint8).reshape(
        num_slices, out_features, n_blocks
    )
    if (scales_u8 == np.uint8(255)).any():
        raise SourceFormatError(
            "MXFP4 UE8M0 scale tensor contains NaN code 255 (0xFF)"
        )

    lo = e2m1_lut[packed & np.uint8(0x0F)]
    hi = e2m1_lut[(packed >> np.uint8(4)) & np.uint8(0x0F)]
    unpacked = np.empty((num_slices, out_features, in_features), dtype=np.float32)
    unpacked[:, :, 0::2] = lo
    unpacked[:, :, 1::2] = hi

    scales_f32 = ue8m0_lut[scales_u8]
    out = (
        unpacked.reshape(num_slices, out_features, n_blocks, MXFP_BLOCK_SIZE)
        * scales_f32[:, :, :, None]
    ).reshape(num_slices, out_features, in_features)
    if not np.isfinite(out).all():
        raise SourceFormatError(
            "dequantized MXFP4 tensor produced non-finite value (overflow)"
        )
    return out


def dequantize_mxfp4_values(
    packed_bytes: bytes | bytearray | memoryview,
    scale_bytes: bytes | bytearray | memoryview,
    shape_packed: tuple[int, ...],
    *,
    backend: str = "auto",
) -> list[float]:
    """Dequantize a 2D or 3D OCP MXFP4 tensor to a flat row-major float list."""
    num_slices, out_features, in_features = _validate_mxfp4_shapes(
        packed_bytes, scale_bytes, shape_packed
    )
    if out_features == 0:
        return []

    np = _try_load_numpy(backend)
    if np is not None:
        arr = _dequantize_mxfp4_np(
            np, packed_bytes, scale_bytes, num_slices, out_features, in_features
        )
        return arr.reshape(-1).tolist()

    in_packed = in_features // 2
    n_blocks = in_features // MXFP_BLOCK_SIZE
    e2m1 = E2M1_LUT
    ue8m0 = UE8M0_LUT
    p_mv = memoryview(packed_bytes)
    s_mv = memoryview(scale_bytes)
    total_rows = num_slices * out_features

    out: list[float] = []
    for row in range(total_rows):
        p_row_base = row * in_packed
        s_row_base = row * n_blocks
        for blk in range(n_blocks):
            sb = s_mv[s_row_base + blk]
            if sb == 255:
                raise SourceFormatError(
                    "MXFP4 UE8M0 scale tensor contains NaN code 255 (0xFF)"
                )
            scale = ue8m0[sb]
            p_blk_base = p_row_base + blk * MXFP4_PACKED_BLOCK_BYTES
            for k in range(MXFP4_PACKED_BLOCK_BYTES):
                byte = p_mv[p_blk_base + k]
                v0 = _to_f32(e2m1[byte & 0x0F] * scale)
                v1 = _to_f32(e2m1[(byte >> 4) & 0x0F] * scale)
                if not math.isfinite(v0) or not math.isfinite(v1):
                    raise SourceFormatError(
                        "dequantized MXFP4 tensor produced non-finite value (overflow)"
                    )
                out.append(v0)
                out.append(v1)
    return out


def dequantize_mxfp4_to_f32(
    packed_bytes: bytes | bytearray | memoryview,
    scale_bytes: bytes | bytearray | memoryview,
    shape_packed: tuple[int, ...],
    *,
    backend: str = "auto",
) -> bytes:
    """Dequantize a 2D or 3D OCP MXFP4 tensor to little-endian `F32` bytes."""
    num_slices, out_features, in_features = _validate_mxfp4_shapes(
        packed_bytes, scale_bytes, shape_packed
    )
    if out_features == 0:
        return b""
    np = _try_load_numpy(backend)
    if np is not None:
        arr = _dequantize_mxfp4_np(
            np, packed_bytes, scale_bytes, num_slices, out_features, in_features
        )
        return arr.astype("<f4", copy=False).tobytes()
    vals = dequantize_mxfp4_values(
        packed_bytes, scale_bytes, shape_packed, backend="stdlib"
    )
    return _f32_bytes_from_list(vals)


def dequantize_mxfp4_to_bf16(
    packed_bytes: bytes | bytearray | memoryview,
    scale_bytes: bytes | bytearray | memoryview,
    shape_packed: tuple[int, ...],
    *,
    backend: str = "auto",
) -> bytes:
    """Dequantize a 2D or 3D OCP MXFP4 tensor to little-endian `BF16` bytes."""
    num_slices, out_features, in_features = _validate_mxfp4_shapes(
        packed_bytes, scale_bytes, shape_packed
    )
    if out_features == 0:
        return b""
    np = _try_load_numpy(backend)
    if np is not None:
        arr = _dequantize_mxfp4_np(
            np, packed_bytes, scale_bytes, num_slices, out_features, in_features
        )
        return _f32_np_to_bf16_bytes(np, arr)
    vals = dequantize_mxfp4_values(
        packed_bytes, scale_bytes, shape_packed, backend="stdlib"
    )
    return _bf16_bytes_from_list(vals)


def encode_mxfp4(
    values: Sequence[float],
    shape: tuple[int, ...],
) -> tuple[bytes, bytes]:
    """Quantize a flat row-major 2D or 3D float sequence to OCP MXFP4 (`U8` + `UE8M0`)."""
    if len(shape) == 2:
        num_slices = 1
        out_features, in_features = shape
    elif len(shape) == 3:
        num_slices, out_features, in_features = shape
    else:
        raise SourceFormatError(
            f"MXFP4 encode shape must be 2D or 3D, got {list(shape)}"
        )
    if num_slices <= 0 or out_features < 0 or in_features <= 0:
        raise SourceFormatError(f"invalid MXFP4 encode shape {list(shape)}")
    if in_features % MXFP_BLOCK_SIZE != 0:
        raise SourceFormatError(
            f"MXFP4 input dimension {in_features} must be divisible by {MXFP_BLOCK_SIZE}"
        )
    total = num_slices * out_features * in_features
    if len(values) != total:
        raise SourceFormatError(
            f"values holds {len(values)} elements, expected {total} for shape {list(shape)}"
        )

    n_blocks = in_features // MXFP_BLOCK_SIZE
    packed_out = bytearray()
    scales_out = bytearray()
    total_rows = num_slices * out_features

    for row in range(total_rows):
        row_start = row * in_features
        for blk in range(n_blocks):
            blk_vals = values[
                row_start + blk * MXFP_BLOCK_SIZE : row_start + (blk + 1) * MXFP_BLOCK_SIZE
            ]
            amax = max(abs(float(v)) for v in blk_vals)
            if amax == 0.0:
                s_code = 0
                scale = 0.0
            else:
                s_code = f32_to_ue8m0(amax / FP4_E2M1_MAX)
                scale = UE8M0_LUT[s_code]
            scales_out.append(s_code)
            for k in range(0, MXFP_BLOCK_SIZE, 2):
                if scale == 0.0:
                    q0, q1 = 0, 0
                else:
                    q0 = f32_to_e2m1_nibble(float(blk_vals[k]) / scale)
                    q1 = f32_to_e2m1_nibble(float(blk_vals[k + 1]) / scale)
                packed_out.append(q0 | (q1 << 4))
    return bytes(packed_out), bytes(scales_out)


# ---------------------------------------------------------------------------
# MXFP8 (OCP E4M3FN + UE8M0 per-32)
# ---------------------------------------------------------------------------


def _validate_mxfp8_shapes(
    fp8_bytes: bytes | bytearray | memoryview,
    scale_bytes: bytes | bytearray | memoryview,
    shape: tuple[int, ...],
) -> tuple[int, int, int]:
    num_slices, out_features, in_features = _validate_fp8_shape(shape)
    if in_features % MXFP_BLOCK_SIZE != 0:
        raise SourceFormatError(
            f"MXFP8 input dimension {in_features} must be divisible by {MXFP_BLOCK_SIZE}"
        )
    expected_data = num_slices * out_features * in_features
    expected_scales = num_slices * out_features * (in_features // MXFP_BLOCK_SIZE)
    if len(fp8_bytes) != expected_data:
        raise SourceFormatError(
            f"MXFP8 payload holds {len(fp8_bytes)} bytes, expected {expected_data} "
            f"for shape {list(shape)}"
        )
    if len(scale_bytes) != expected_scales:
        raise SourceFormatError(
            f"MXFP8 scale payload holds {len(scale_bytes)} bytes, expected "
            f"{expected_scales} for shape {list(shape)}"
        )
    return num_slices, out_features, in_features


def _dequantize_mxfp8_np(
    np,
    fp8_bytes: bytes | bytearray | memoryview,
    scale_bytes: bytes | bytearray | memoryview,
    num_slices: int,
    out_features: int,
    in_features: int,
):
    n_blocks = in_features // MXFP_BLOCK_SIZE
    e4m3_lut = np.asarray(FP8_E4M3_LUT, dtype=np.float32)
    ue8m0_lut = np.asarray(UE8M0_LUT, dtype=np.float32)

    raw = np.frombuffer(fp8_bytes, dtype=np.uint8).reshape(
        num_slices, out_features, n_blocks, MXFP_BLOCK_SIZE
    )
    scales_u8 = np.frombuffer(scale_bytes, dtype=np.uint8).reshape(
        num_slices, out_features, n_blocks
    )
    if (scales_u8 == np.uint8(255)).any():
        raise SourceFormatError(
            "MXFP8 UE8M0 scale tensor contains NaN code 255 (0xFF)"
        )
    vals = e4m3_lut[raw]
    if np.isnan(vals).any():
        raise SourceFormatError(
            "MXFP8 weight tensor contains E4M3FN NaN byte (0x7F/0xFF)"
        )
    scales_f32 = ue8m0_lut[scales_u8]
    out = (vals * scales_f32[:, :, :, None]).reshape(
        num_slices, out_features, in_features
    )
    if not np.isfinite(out).all():
        raise SourceFormatError(
            "dequantized MXFP8 tensor produced non-finite value (overflow)"
        )
    return out


def dequantize_mxfp8_values(
    fp8_bytes: bytes | bytearray | memoryview,
    scale_bytes: bytes | bytearray | memoryview,
    shape: tuple[int, ...],
    *,
    backend: str = "auto",
) -> list[float]:
    """Dequantize a 2D or 3D OCP MXFP8 tensor to a flat row-major float list."""
    num_slices, out_features, in_features = _validate_mxfp8_shapes(
        fp8_bytes, scale_bytes, shape
    )
    if out_features == 0:
        return []

    np = _try_load_numpy(backend)
    if np is not None:
        arr = _dequantize_mxfp8_np(
            np, fp8_bytes, scale_bytes, num_slices, out_features, in_features
        )
        return arr.reshape(-1).tolist()

    n_blocks = in_features // MXFP_BLOCK_SIZE
    e4m3 = FP8_E4M3_LUT
    ue8m0 = UE8M0_LUT
    d_mv = memoryview(fp8_bytes)
    s_mv = memoryview(scale_bytes)
    total_rows = num_slices * out_features

    out: list[float] = []
    for row in range(total_rows):
        d_row_base = row * in_features
        s_row_base = row * n_blocks
        for blk in range(n_blocks):
            sb = s_mv[s_row_base + blk]
            if sb == 255:
                raise SourceFormatError(
                    "MXFP8 UE8M0 scale tensor contains NaN code 255 (0xFF)"
                )
            scale = ue8m0[sb]
            d_blk_base = d_row_base + blk * MXFP_BLOCK_SIZE
            for k in range(MXFP_BLOCK_SIZE):
                w = e4m3[d_mv[d_blk_base + k]]
                if math.isnan(w):
                    raise SourceFormatError(
                        "MXFP8 weight tensor contains E4M3FN NaN byte (0x7F/0xFF)"
                    )
                v = _to_f32(w * scale)
                if not math.isfinite(v):
                    raise SourceFormatError(
                        "dequantized MXFP8 tensor produced non-finite value (overflow)"
                    )
                out.append(v)
    return out


def dequantize_mxfp8_to_f32(
    fp8_bytes: bytes | bytearray | memoryview,
    scale_bytes: bytes | bytearray | memoryview,
    shape: tuple[int, ...],
    *,
    backend: str = "auto",
) -> bytes:
    """Dequantize a 2D or 3D OCP MXFP8 tensor to little-endian `F32` bytes."""
    num_slices, out_features, in_features = _validate_mxfp8_shapes(
        fp8_bytes, scale_bytes, shape
    )
    if out_features == 0:
        return b""
    np = _try_load_numpy(backend)
    if np is not None:
        arr = _dequantize_mxfp8_np(
            np, fp8_bytes, scale_bytes, num_slices, out_features, in_features
        )
        return arr.astype("<f4", copy=False).tobytes()
    vals = dequantize_mxfp8_values(fp8_bytes, scale_bytes, shape, backend="stdlib")
    return _f32_bytes_from_list(vals)


def dequantize_mxfp8_to_bf16(
    fp8_bytes: bytes | bytearray | memoryview,
    scale_bytes: bytes | bytearray | memoryview,
    shape: tuple[int, ...],
    *,
    backend: str = "auto",
) -> bytes:
    """Dequantize a 2D or 3D OCP MXFP8 tensor to little-endian `BF16` bytes."""
    num_slices, out_features, in_features = _validate_mxfp8_shapes(
        fp8_bytes, scale_bytes, shape
    )
    if out_features == 0:
        return b""
    np = _try_load_numpy(backend)
    if np is not None:
        arr = _dequantize_mxfp8_np(
            np, fp8_bytes, scale_bytes, num_slices, out_features, in_features
        )
        return _f32_np_to_bf16_bytes(np, arr)
    vals = dequantize_mxfp8_values(fp8_bytes, scale_bytes, shape, backend="stdlib")
    return _bf16_bytes_from_list(vals)


def encode_mxfp8(
    values: Sequence[float],
    shape: tuple[int, ...],
) -> tuple[bytes, bytes]:
    """Quantize a flat row-major 2D or 3D float sequence to OCP MXFP8 (`E4M3FN` + `UE8M0`)."""
    num_slices, out_features, in_features = _validate_fp8_shape(shape)
    if in_features % MXFP_BLOCK_SIZE != 0:
        raise SourceFormatError(
            f"MXFP8 input dimension {in_features} must be divisible by {MXFP_BLOCK_SIZE}"
        )
    total = num_slices * out_features * in_features
    if len(values) != total:
        raise SourceFormatError(
            f"values holds {len(values)} elements, expected {total} for shape {list(shape)}"
        )

    n_blocks = in_features // MXFP_BLOCK_SIZE
    data_out = bytearray()
    scales_out = bytearray()
    total_rows = num_slices * out_features

    for row in range(total_rows):
        row_start = row * in_features
        for blk in range(n_blocks):
            blk_vals = values[
                row_start + blk * MXFP_BLOCK_SIZE : row_start + (blk + 1) * MXFP_BLOCK_SIZE
            ]
            amax = max(abs(float(v)) for v in blk_vals)
            if amax == 0.0:
                s_code = 0
                scale = 0.0
            else:
                s_code = f32_to_ue8m0(amax / FP8_E4M3_MAX)
                scale = UE8M0_LUT[s_code]
            scales_out.append(s_code)
            for v in blk_vals:
                data_out.append(0 if scale == 0.0 else f32_to_fp8_e4m3(float(v) / scale))
    return bytes(data_out), bytes(scales_out)


# ---------------------------------------------------------------------------
# Checkpoint-level format detection, companion discovery, and streaming decode
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SourceTensorSpec:
    """Resolved source weight codec metadata for one 2D or 3D tensor."""

    weight_key: str
    format: str  # "bf16" | "f16" | "f32" | "fp8" | "nvfp4" | "mxfp4" | "mxfp8"
    unpacked_shape: tuple[int, ...]
    scale_shard_path: Path | None = None
    scale_header: SourceHeader | None = None
    scale_entry: HeaderEntry | None = None
    outer_scales: tuple[float, ...] = ()
    fp8_scale_mode: str | None = None  # "block" | "channel" | "tensor"
    fp8_block_size: tuple[int, int] | None = None
    fp8_tensor_scales: tuple[float, ...] = ()
    companion_keys: tuple[str, ...] = ()


def _quant_config_hints(config: dict | None) -> tuple[str | None, tuple[int, int] | None]:
    """Extract normalized `(quant_hint, weight_block_size)` from `config.json`."""
    if not isinstance(config, dict):
        return None, None
    q_cfgs: list[dict] = []
    if isinstance(config.get("quantization_config"), dict):
        q_cfgs.append(config["quantization_config"])
    text_cfg = config.get("text_config")
    if isinstance(text_cfg, dict) and isinstance(text_cfg.get("quantization_config"), dict):
        q_cfgs.append(text_cfg["quantization_config"])

    hint: str | None = None
    block_size: tuple[int, int] | None = None
    for q_cfg in q_cfgs:
        for field in ("quant_method", "quant_algo", "mode"):
            raw = q_cfg.get(field)
            if isinstance(raw, str) and raw.strip():
                low = raw.strip().lower()
                if low in ("mxfp4", "mxfp8", "nvfp4", "fp8", "finegrained_fp8", "modelopt", "compressed-tensors"):
                    if hint is None or low in ("mxfp4", "mxfp8", "nvfp4"):
                        hint = low
        wbs = q_cfg.get("weight_block_size")
        if wbs is not None and block_size is None:
            if (
                not isinstance(wbs, list)
                or len(wbs) != 2
                or any(isinstance(x, bool) or not isinstance(x, int) or x <= 0 for x in wbs)
            ):
                raise SourceFormatError(
                    f"config quantization_config.weight_block_size must be two positive ints, got {wbs!r}"
                )
            block_size = (wbs[0], wbs[1])
    return hint, block_size


def _candidate_scale_keys_for_fp8(key: str) -> tuple[str, ...]:
    cands: list[str] = [f"{key}_scale_inv", f"{key}_scale", f"{key}_scales"]
    if key.endswith(".weight"):
        stem = key[: -len(".weight")]
        cands.extend([f"{stem}.scale_inv", f"{stem}.scale", f"{stem}.scales"])
    elif key.endswith("_weight"):
        stem = key[: -len("_weight")]
        cands.extend([f"{stem}_scale_inv", f"{stem}_scale", f"{stem}_scales"])
    return tuple(dict.fromkeys(cands))


def _candidate_scale_keys_for_mxfp(key: str) -> tuple[str, ...]:
    cands: list[str] = [f"{key}_scales", f"{key}_scale"]
    if key.endswith(".blocks"):
        stem = key[: -len(".blocks")]
        cands.extend([f"{stem}.scales", f"{stem}.scale"])
    elif key.endswith("_blocks"):
        stem = key[: -len("_blocks")]
        cands.extend([f"{stem}_scales", f"{stem}_scale"])
    elif key.endswith(".weight"):
        stem = key[: -len(".weight")]
        cands.extend([f"{stem}.scales", f"{stem}.scale"])
    elif key.endswith("_weight"):
        stem = key[: -len("_weight")]
        cands.extend([f"{stem}_scales", f"{stem}_scale"])
    return tuple(dict.fromkeys(cands))


def _candidate_extra_companions(key: str) -> tuple[str, ...]:
    cands: list[str] = [
        f"{key}_input_scale",
        f"{key}_amax",
        f"{key}_outer_scale_denominator",
        f"{key}_scale_2",
    ]
    if key.endswith(".weight"):
        stem = key[: -len(".weight")]
        cands.extend([f"{stem}.input_scale", f"{stem}.activation_scale"])
    elif key.endswith("_weight"):
        stem = key[: -len("_weight")]
        cands.append(f"{stem}_input_scale")
    elif key.endswith(".blocks"):
        stem = key[: -len(".blocks")]
        cands.extend([f"{stem}.input_scale", f"{stem}.activation_scale"])
    elif key.endswith("_blocks"):
        stem = key[: -len("_blocks")]
        cands.append(f"{stem}_input_scale")
    return tuple(dict.fromkeys(cands))


def discover_companion_keys(
    weight_map: dict[str, str],
    headers: dict[str, SourceHeader],
    config: dict | None = None,
) -> frozenset[str]:
    """Identify companion scale/metadata keys belonging to FP8/NVFP4/MXFP4/MXFP8 weights.

    Only keys attached to an existing 2D/3D `F8_E4M3` / `F8_E4M3FN` / `U8` weight
    tensor are marked as companions, so unrelated preserved `*.scale` tensors
    (e.g. `q_l2_clip.scale`) are never touched.
    """
    all_keys = set(weight_map)
    companions: set[str] = set()
    # Ignore unused config parameter beyond potential future hint extension.
    _ = config

    for key, shard_name in weight_map.items():
        if key.endswith(_COMPANION_SUFFIXES):
            continue
        entry = headers[shard_name].entry(key)
        if entry.dtype not in (*FP8_DATA_DTYPES, "U8"):
            continue
        if len(entry.shape) not in (2, 3):
            continue

        if entry.dtype in FP8_DATA_DTYPES:
            candidates = _candidate_scale_keys_for_fp8(key) + _candidate_extra_companions(key)
        else:
            candidates = _candidate_scale_keys_for_mxfp(key) + _candidate_extra_companions(key)

        for cand in candidates:
            if cand != key and cand in all_keys:
                companions.add(cand)
    return frozenset(companions)


def _resolve_single_nvfp4(
    source_dir: Path,
    weight_map: dict[str, str],
    headers: dict[str, SourceHeader],
    key: str,
    entry: HeaderEntry,
) -> SourceTensorSpec:
    if len(entry.shape) not in (2, 3):
        raise Nvfp4Error(
            f"NVFP4 weight '{key}' must be 2D or 3D, got shape {list(entry.shape)}"
        )
    all_keys = set(weight_map)
    companions = resolve_nvfp4_companion_keys(key, all_keys)

    scale_shard = weight_map[companions.scale_key]
    scale_header = headers[scale_shard]
    scale_entry = scale_header.entry(companions.scale_key)
    if scale_entry.dtype not in FP8_SCALE_DTYPES:
        raise Nvfp4Error(
            f"NVFP4 scale tensor '{companions.scale_key}' has dtype "
            f"'{scale_entry.dtype}', expected one of {FP8_SCALE_DTYPES}"
        )

    in_features = entry.shape[-1] * 2
    if in_features % NVFP4_BLOCK_SIZE != 0:
        raise Nvfp4Error(
            f"NVFP4 weight '{key}' unpacked input dimension {in_features} "
            f"is not divisible by {NVFP4_BLOCK_SIZE}"
        )
    expected_scale_shape = (*entry.shape[:-1], in_features // NVFP4_BLOCK_SIZE)
    if scale_entry.shape != expected_scale_shape:
        raise Nvfp4Error(
            f"NVFP4 scale tensor '{companions.scale_key}' has shape "
            f"{list(scale_entry.shape)}, expected {list(expected_scale_shape)}"
        )

    num_slices = entry.shape[0] if len(entry.shape) == 3 else 1

    def _read_meta(meta_key: str) -> tuple[float, ...]:
        m_shard = weight_map[meta_key]
        m_header = headers[m_shard]
        m_entry = m_header.entry(meta_key)
        raw = read_payload(source_dir / m_shard, m_header, m_entry)
        return decode_float_metadata(raw, m_entry.dtype, meta_key)

    used_companions = [companions.scale_key]
    if companions.scale_2_key is not None:
        used_companions.append(companions.scale_2_key)
        s2_vals = _read_meta(companions.scale_2_key)
        outer_scales = compute_outer_scales(
            num_slices=num_slices, weight_scale_2=s2_vals
        )
    else:
        assert companions.amax_key is not None
        used_companions.append(companions.amax_key)
        amax_vals = _read_meta(companions.amax_key)
        if companions.denom_key is not None:
            used_companions.append(companions.denom_key)
            denom_vals: tuple[float, ...] | None = _read_meta(companions.denom_key)
        else:
            denom_vals = None
        outer_scales = compute_outer_scales(
            num_slices=num_slices,
            amax=amax_vals,
            outer_scale_denominator=denom_vals,
        )

    return SourceTensorSpec(
        weight_key=key,
        format="nvfp4",
        unpacked_shape=(*entry.shape[:-1], in_features),
        scale_shard_path=source_dir / scale_shard,
        scale_header=scale_header,
        scale_entry=scale_entry,
        outer_scales=outer_scales,
        companion_keys=tuple(used_companions),
    )


def _resolve_single_mxfp4(
    source_dir: Path,
    weight_map: dict[str, str],
    headers: dict[str, SourceHeader],
    key: str,
    entry: HeaderEntry,
    scale_key: str,
) -> SourceTensorSpec:
    if len(entry.shape) not in (2, 3):
        raise SourceFormatError(
            f"MXFP4 weight '{key}' must be 2D or 3D, got shape {list(entry.shape)}"
        )
    in_features = entry.shape[-1] * 2
    if in_features % MXFP_BLOCK_SIZE != 0:
        raise SourceFormatError(
            f"MXFP4 weight '{key}' unpacked input dimension {in_features} "
            f"is not divisible by {MXFP_BLOCK_SIZE}"
        )
    scale_shard = weight_map[scale_key]
    scale_header = headers[scale_shard]
    scale_entry = scale_header.entry(scale_key)
    if scale_entry.dtype not in UE8M0_SCALE_DTYPES:
        raise SourceFormatError(
            f"MXFP4 scale tensor '{scale_key}' has dtype '{scale_entry.dtype}', "
            f"expected one of {UE8M0_SCALE_DTYPES}"
        )
    expected_scale_shape = (*entry.shape[:-1], in_features // MXFP_BLOCK_SIZE)
    if scale_entry.shape != expected_scale_shape:
        raise SourceFormatError(
            f"MXFP4 scale tensor '{scale_key}' has shape {list(scale_entry.shape)}, "
            f"expected {list(expected_scale_shape)}"
        )
    return SourceTensorSpec(
        weight_key=key,
        format="mxfp4",
        unpacked_shape=(*entry.shape[:-1], in_features),
        scale_shard_path=source_dir / scale_shard,
        scale_header=scale_header,
        scale_entry=scale_entry,
        companion_keys=(scale_key,),
    )


def _resolve_single_mxfp8(
    source_dir: Path,
    weight_map: dict[str, str],
    headers: dict[str, SourceHeader],
    key: str,
    entry: HeaderEntry,
    scale_key: str,
) -> SourceTensorSpec:
    if len(entry.shape) not in (2, 3):
        raise SourceFormatError(
            f"MXFP8 weight '{key}' must be 2D or 3D, got shape {list(entry.shape)}"
        )
    in_features = entry.shape[-1]
    if in_features % MXFP_BLOCK_SIZE != 0:
        raise SourceFormatError(
            f"MXFP8 weight '{key}' input dimension {in_features} "
            f"is not divisible by {MXFP_BLOCK_SIZE}"
        )
    scale_shard = weight_map[scale_key]
    scale_header = headers[scale_shard]
    scale_entry = scale_header.entry(scale_key)
    if scale_entry.dtype not in UE8M0_SCALE_DTYPES:
        raise SourceFormatError(
            f"MXFP8 scale tensor '{scale_key}' has dtype '{scale_entry.dtype}', "
            f"expected one of {UE8M0_SCALE_DTYPES}"
        )
    expected_scale_shape = (*entry.shape[:-1], in_features // MXFP_BLOCK_SIZE)
    if scale_entry.shape != expected_scale_shape:
        raise SourceFormatError(
            f"MXFP8 scale tensor '{scale_key}' has shape {list(scale_entry.shape)}, "
            f"expected {list(expected_scale_shape)}"
        )
    return SourceTensorSpec(
        weight_key=key,
        format="mxfp8",
        unpacked_shape=entry.shape,
        scale_shard_path=source_dir / scale_shard,
        scale_header=scale_header,
        scale_entry=scale_entry,
        companion_keys=(scale_key,),
    )


def _resolve_single_fp8(
    source_dir: Path,
    weight_map: dict[str, str],
    headers: dict[str, SourceHeader],
    key: str,
    entry: HeaderEntry,
    scale_key: str,
    *,
    config_block_size: tuple[int, int] | None,
) -> SourceTensorSpec:
    num_slices, _, _ = _validate_fp8_shape(entry.shape)
    scale_shard = weight_map[scale_key]
    scale_header = headers[scale_shard]
    scale_entry = scale_header.entry(scale_key)
    if scale_entry.dtype not in FLOAT_META_DTYPES:
        raise SourceFormatError(
            f"FP8 scale tensor '{scale_key}' has dtype '{scale_entry.dtype}', "
            f"expected one of {FLOAT_META_DTYPES}"
        )
    prefer_block = config_block_size is not None or scale_key.endswith(
        ("_scale_inv", ".scale_inv")
    )
    scale_mode, resolved_bs = resolve_fp8_scale_mode(
        entry.shape,
        scale_entry.shape,
        block_size=config_block_size,
        weight_key=key,
        scale_key=scale_key,
        prefer_block=prefer_block,
    )
    tensor_scales: tuple[float, ...] = ()
    if scale_mode == "tensor":
        raw = read_payload(source_dir / scale_shard, scale_header, scale_entry)
        decoded = _decode_float_scale_tensor(raw, scale_entry.dtype, scale_key)
        if len(decoded) == 1:
            tensor_scales = decoded * num_slices
        elif len(decoded) == num_slices:
            tensor_scales = decoded
        else:  # pragma: no cover - defensive invariant
            raise SourceFormatError(
                f"FP8 per-tensor scale '{scale_key}' has {len(decoded)} entries, "
                f"expected 1 or {num_slices}"
            )
    return SourceTensorSpec(
        weight_key=key,
        format="fp8",
        unpacked_shape=entry.shape,
        scale_shard_path=source_dir / scale_shard,
        scale_header=scale_header,
        scale_entry=scale_entry,
        fp8_scale_mode=scale_mode,
        fp8_block_size=resolved_bs,
        fp8_tensor_scales=tensor_scales,
        companion_keys=(scale_key,),
    )


def resolve_source_tensor(
    source_dir: Path,
    weight_map: dict[str, str],
    headers: dict[str, SourceHeader],
    key: str,
    *,
    config: dict | None = None,
    require_quantizable: bool = True,
) -> SourceTensorSpec | None:
    """Resolve the source weight codec for `key`.

    When `require_quantizable=False` (used for preserved tensors), returns
    `None` for plain dense tensors that do not need decoding, and returns a
    `SourceTensorSpec` for encoded formats (`fp8`/`nvfp4`/`mxfp4`/`mxfp8`) or
    dense `f16`/`f32` tensors.
    """
    shard_name = weight_map[key]
    entry = headers[shard_name].entry(key)
    quant_hint, config_block_size = _quant_config_hints(config)

    if entry.dtype == "BF16":
        if not require_quantizable:
            return None
        return SourceTensorSpec(
            weight_key=key, format="bf16", unpacked_shape=entry.shape
        )
    if entry.dtype == "F16":
        return SourceTensorSpec(
            weight_key=key, format="f16", unpacked_shape=entry.shape
        )
    if entry.dtype == "F32":
        return SourceTensorSpec(
            weight_key=key, format="f32", unpacked_shape=entry.shape
        )

    if entry.dtype in FP8_DATA_DTYPES:
        scale_key = next(
            (c for c in _candidate_scale_keys_for_fp8(key) if c in weight_map),
            None,
        )
        if scale_key is None:
            raise SourceFormatError(
                f"FP8/MXFP8 weight '{key}' is missing its companion scale tensor"
            )
        scale_entry = headers[weight_map[scale_key]].entry(scale_key)
        if scale_entry.dtype in UE8M0_SCALE_DTYPES or quant_hint == "mxfp8":
            return _resolve_single_mxfp8(
                source_dir, weight_map, headers, key, entry, scale_key
            )
        return _resolve_single_fp8(
            source_dir,
            weight_map,
            headers,
            key,
            entry,
            scale_key,
            config_block_size=config_block_size,
        )

    if entry.dtype == "U8":
        if not require_quantizable and len(entry.shape) not in (2, 3):
            return None

        # 1. Explicit MXFP8 with raw U8 E4M3FN bytes
        if quant_hint == "mxfp8":
            scale_key = next(
                (c for c in _candidate_scale_keys_for_mxfp(key) if c in weight_map),
                None,
            )
            if scale_key is None:
                raise SourceFormatError(
                    f"MXFP8 weight '{key}' is missing its companion UE8M0 scale tensor"
                )
            return _resolve_single_mxfp8(
                source_dir, weight_map, headers, key, entry, scale_key
            )

        has_nvfp4_outer = (
            f"{key}_amax" in weight_map or f"{key}_scale_2" in weight_map
        )
        is_blocks_key = key.endswith((".blocks", "_blocks"))

        # 2. NVFP4 (explicit outer scale or modelopt/nvfp4 config hint)
        if has_nvfp4_outer or (
            quant_hint in ("modelopt", "nvfp4") and not is_blocks_key
        ):
            return _resolve_single_nvfp4(
                source_dir, weight_map, headers, key, entry
            )

        # 3. MXFP4 (`.blocks`/`_blocks`, mxfp4 hint, or U8 UE8M0 per-32 companion)
        mxfp_scale_key = next(
            (c for c in _candidate_scale_keys_for_mxfp(key) if c in weight_map),
            None,
        )
        if is_blocks_key or quant_hint == "mxfp4":
            if mxfp_scale_key is None:
                raise SourceFormatError(
                    f"MXFP4 weight '{key}' is missing its companion UE8M0 scale tensor"
                )
            return _resolve_single_mxfp4(
                source_dir, weight_map, headers, key, entry, mxfp_scale_key
            )

        if mxfp_scale_key is not None:
            sc_entry = headers[weight_map[mxfp_scale_key]].entry(mxfp_scale_key)
            if (
                len(entry.shape) in (2, 3)
                and sc_entry.dtype in UE8M0_SCALE_DTYPES
                and (entry.shape[-1] * 2) % MXFP_BLOCK_SIZE == 0
                and sc_entry.shape
                == (*entry.shape[:-1], (entry.shape[-1] * 2) // MXFP_BLOCK_SIZE)
            ):
                return _resolve_single_mxfp4(
                    source_dir, weight_map, headers, key, entry, mxfp_scale_key
                )
            # Fall through to NVFP4 validation for clearer diagnostics on U8 + _scale
            if f"{key}_scale" in weight_map:
                return _resolve_single_nvfp4(
                    source_dir, weight_map, headers, key, entry
                )

        if not require_quantizable:
            return None
        raise SourceFormatError(
            f"U8 quantized weight '{key}' has no recognized NVFP4, MXFP4, or MXFP8 "
            "companion scale tensor"
        )

    if not require_quantizable:
        return None
    raise SourceFormatError(
        f"'{key}': unsupported quantized source dtype '{entry.dtype}'; expected one of "
        "BF16, F16, F32, F8_E4M3, or packed U8 (NVFP4/MXFP4/MXFP8)"
    )


def resolve_source_formats(
    source_dir: Path,
    weight_map: dict[str, str],
    headers: dict[str, SourceHeader],
    quantized_keys: Sequence[str],
    preserved_keys: Sequence[str] = (),
    *,
    config: dict | None = None,
) -> dict[str, SourceTensorSpec]:
    """Resolve source weight codecs for all quantized and encoded preserved keys."""
    resolved: dict[str, SourceTensorSpec] = {}
    for key in quantized_keys:
        spec = resolve_source_tensor(
            source_dir,
            weight_map,
            headers,
            key,
            config=config,
            require_quantizable=True,
        )
        assert spec is not None
        resolved[key] = spec
    for key in preserved_keys:
        spec = resolve_source_tensor(
            source_dir,
            weight_map,
            headers,
            key,
            config=config,
            require_quantizable=False,
        )
        if spec is not None:
            resolved[key] = spec
    return resolved


# ---------------------------------------------------------------------------
# Bounded row-block streaming decoders (F32 and BF16)
# ---------------------------------------------------------------------------


def decode_source_rows_to_f32(
    source_path: Path,
    header: SourceHeader,
    source_entry: HeaderEntry,
    spec: SourceTensorSpec,
    slice_idx: int,
    row_start: int,
    rows: int,
    *,
    backend: str = "auto",
) -> bytes:
    """Read and decode `[rows, in_features]` of slice `slice_idx` to `F32` bytes."""
    if len(spec.unpacked_shape) == 3:
        _, out_features, in_features = spec.unpacked_shape
    else:
        out_features, in_features = spec.unpacked_shape
    global_row = slice_idx * out_features + row_start
    fmt = spec.format

    if fmt == "f32":
        row_bytes = in_features * F32_ITEM_BYTES
        raw = read_payload_range(
            source_path, header, source_entry, global_row * row_bytes, rows * row_bytes
        )
        return decode_f32_to_f32(raw, backend=backend)

    if fmt == "f16":
        row_bytes = in_features * F16_ITEM_BYTES
        raw = read_payload_range(
            source_path, header, source_entry, global_row * row_bytes, rows * row_bytes
        )
        return decode_f16_to_f32(raw, backend=backend)

    if fmt == "bf16":
        row_bytes = in_features * BF16_ITEM_BYTES
        raw = read_payload_range(
            source_path, header, source_entry, global_row * row_bytes, rows * row_bytes
        )
        np = _try_load_numpy(backend)
        if np is not None:
            u16 = np.frombuffer(raw, dtype="<u2")
            f32 = (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
            return f32.astype("<f4", copy=False).tobytes()
        u16s = struct.unpack(f"<{rows * in_features}H", raw)
        return _f32_bytes_from_list([bf16_u16_to_f32(u) for u in u16s])

    if fmt == "nvfp4":
        assert spec.scale_shard_path is not None
        assert spec.scale_header is not None
        assert spec.scale_entry is not None
        in_packed = in_features // 2
        scale_cols = in_features // NVFP4_BLOCK_SIZE
        raw_packed = read_payload_range(
            source_path, header, source_entry, global_row * in_packed, rows * in_packed
        )
        raw_scales = read_payload_range(
            spec.scale_shard_path,
            spec.scale_header,
            spec.scale_entry,
            global_row * scale_cols,
            rows * scale_cols,
        )
        return dequantize_nvfp4_to_f32(
            raw_packed,
            raw_scales,
            (rows, in_packed),
            outer_scale=spec.outer_scales[slice_idx],
            backend=backend,
        )

    if fmt == "mxfp4":
        assert spec.scale_shard_path is not None
        assert spec.scale_header is not None
        assert spec.scale_entry is not None
        in_packed = in_features // 2
        scale_cols = in_features // MXFP_BLOCK_SIZE
        raw_packed = read_payload_range(
            source_path, header, source_entry, global_row * in_packed, rows * in_packed
        )
        raw_scales = read_payload_range(
            spec.scale_shard_path,
            spec.scale_header,
            spec.scale_entry,
            global_row * scale_cols,
            rows * scale_cols,
        )
        return dequantize_mxfp4_to_f32(
            raw_packed, raw_scales, (rows, in_packed), backend=backend
        )

    if fmt == "mxfp8":
        assert spec.scale_shard_path is not None
        assert spec.scale_header is not None
        assert spec.scale_entry is not None
        scale_cols = in_features // MXFP_BLOCK_SIZE
        raw_data = read_payload_range(
            source_path, header, source_entry, global_row * in_features, rows * in_features
        )
        raw_scales = read_payload_range(
            spec.scale_shard_path,
            spec.scale_header,
            spec.scale_entry,
            global_row * scale_cols,
            rows * scale_cols,
        )
        return dequantize_mxfp8_to_f32(
            raw_data, raw_scales, (rows, in_features), backend=backend
        )

    if fmt == "fp8":
        assert spec.scale_shard_path is not None
        assert spec.scale_header is not None
        assert spec.scale_entry is not None
        assert spec.fp8_scale_mode is not None
        raw_fp8 = read_payload_range(
            source_path, header, source_entry, global_row * in_features, rows * in_features
        )
        scale_mode = spec.fp8_scale_mode
        s_item = _float_dtype_item_bytes(spec.scale_entry.dtype, spec.scale_entry.name)
        scale_row_offset = 0
        if scale_mode == "tensor":
            scales_slice: Sequence[float] = (spec.fp8_tensor_scales[slice_idx],)
        elif scale_mode == "channel":
            raw_s = read_payload_range(
                spec.scale_shard_path,
                spec.scale_header,
                spec.scale_entry,
                global_row * s_item,
                rows * s_item,
            )
            scales_slice = _decode_float_scale_tensor(
                raw_s, spec.scale_entry.dtype, spec.scale_entry.name
            )
        else:
            assert spec.fp8_block_size is not None
            bh, bw = spec.fp8_block_size
            sb_rows_total = math.ceil(out_features / bh)
            sb_cols = math.ceil(in_features / bw)
            sb_start = row_start // bh
            sb_end = (row_start + rows - 1) // bh + 1
            sb_count = sb_end - sb_start
            scale_row_offset = sb_start
            s_global_row = slice_idx * sb_rows_total + sb_start
            raw_s = read_payload_range(
                spec.scale_shard_path,
                spec.scale_header,
                spec.scale_entry,
                s_global_row * sb_cols * s_item,
                sb_count * sb_cols * s_item,
            )
            scales_slice = _decode_float_scale_tensor(
                raw_s, spec.scale_entry.dtype, spec.scale_entry.name
            )

        np = _try_load_numpy(backend)
        if np is not None:
            arr = _dequantize_fp8_rows_np(
                np,
                raw_fp8,
                rows,
                in_features,
                scale_mode=scale_mode,
                scales=scales_slice,
                block_size=spec.fp8_block_size,
                row_offset=row_start,
                scale_row_offset=scale_row_offset,
            )
            return arr.astype("<f4", copy=False).tobytes()
        vals = _dequantize_fp8_rows_stdlib(
            raw_fp8,
            rows,
            in_features,
            scale_mode=scale_mode,
            scales=scales_slice,
            block_size=spec.fp8_block_size,
            row_offset=row_start,
            scale_row_offset=scale_row_offset,
        )
        return _f32_bytes_from_list(vals)

    raise SourceFormatError(f"unsupported source format '{fmt}' for '{spec.weight_key}'")


def decode_source_rows_to_bf16(
    source_path: Path,
    header: SourceHeader,
    source_entry: HeaderEntry,
    spec: SourceTensorSpec,
    slice_idx: int,
    row_start: int,
    rows: int,
    *,
    backend: str = "auto",
) -> bytes:
    """Read and decode `[rows, in_features]` of slice `slice_idx` to `BF16` bytes."""
    if spec.format == "bf16":
        if len(spec.unpacked_shape) == 3:
            _, out_features, in_features = spec.unpacked_shape
        else:
            out_features, in_features = spec.unpacked_shape
        global_row = slice_idx * out_features + row_start
        row_bytes = in_features * BF16_ITEM_BYTES
        return bytes(
            read_payload_range(
                source_path, header, source_entry, global_row * row_bytes, rows * row_bytes
            )
        )
    f32_bytes = decode_source_rows_to_f32(
        source_path,
        header,
        source_entry,
        spec,
        slice_idx,
        row_start,
        rows,
        backend=backend,
    )
    return decode_f32_to_bf16(f32_bytes, backend=backend)


__all__ = [
    "DEFAULT_FP8_BLOCK_SIZE",
    "DEFAULT_OUTER_SCALE_DENOMINATOR",
    "DENSE_SOURCE_DTYPES",
    "E2M1_LUT",
    "ENCODED_SOURCE_FORMATS",
    "F16_ITEM_BYTES",
    "F32_ITEM_BYTES",
    "FLOAT_META_DTYPES",
    "FP4_E2M1_MAX",
    "FP8_DATA_DTYPES",
    "FP8_E4M3_LUT",
    "FP8_E4M3_MAX",
    "FP8_SCALE_DTYPES",
    "MXFP4_PACKED_BLOCK_BYTES",
    "MXFP_BLOCK_SIZE",
    "NVFP4_BLOCK_SIZE",
    "NVFP4_PACKED_BLOCK_BYTES",
    "SUPPORTED_SOURCE_FORMATS",
    "UE8M0_LUT",
    "UE8M0_SCALE_DTYPES",
    "Nvfp4Error",
    "SourceFormatError",
    "SourceTensorSpec",
    "canonical_weight_key",
    "compute_outer_scales",
    "decode_f16_to_bf16",
    "decode_f16_to_f32",
    "decode_f32_to_bf16",
    "decode_f32_to_f32",
    "decode_float_metadata",
    "decode_source_rows_to_bf16",
    "decode_source_rows_to_f32",
    "dequantize_fp8_to_bf16",
    "dequantize_fp8_to_f32",
    "dequantize_fp8_values",
    "dequantize_mxfp4_to_bf16",
    "dequantize_mxfp4_to_f32",
    "dequantize_mxfp4_values",
    "dequantize_mxfp8_to_bf16",
    "dequantize_mxfp8_to_f32",
    "dequantize_mxfp8_values",
    "dequantize_nvfp4_to_bf16",
    "dequantize_nvfp4_to_f32",
    "dequantize_nvfp4_values",
    "discover_companion_keys",
    "e2m1_nibble_to_f32",
    "encode_fp8_blockwise",
    "encode_mxfp4",
    "encode_mxfp8",
    "encode_nvfp4",
    "f16_u16_to_f32",
    "f32_to_e2m1_nibble",
    "f32_to_fp8_e4m3",
    "f32_to_ue8m0",
    "fp8_e4m3_to_f32",
    "resolve_fp8_scale_mode",
    "resolve_nvfp4_companion_keys",
    "resolve_source_formats",
    "resolve_source_tensor",
    "ue8m0_to_f32",
]
