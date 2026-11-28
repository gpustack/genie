"""Offline runtime-transparent R1 Hadamard residual pre-rotation (QuaRot / SpinQuant).

Applies an exact orthogonal block-Hadamard transform `Q = diag(s) @ H_B`
(`Q @ Q^T = Q^T @ Q = I`, default `block_size = 128`) across the residual
stream of a Qwen3.5 / Qwen3.8 checkpoint before quantization so activation
outliers are spread evenly across every block with zero runtime kernel
changes and standard MLX-compatible safetensors output.

Invariance proof (row-vector convention `y = x @ W^T`, rotated residual
`x_tilde = x @ Q`):
- Embeddings: `E' = E @ Q`, so `E'[tok] = E[tok] @ Q`.
- Vision merger output (VLM): `W_fc2' = Q^T @ W_fc2`, `b_fc2' = b_fc2 @ Q`.
- Centered Qwen3.5 RMSNorm (`gamma_eff = w_stored + norm_offset`, `norm_offset = 1.0`):
  `RMSNorm(x @ Q, w_stored=0) = rms(x) @ Q` because `||x @ Q||_2 == ||x||_2`.
  Fold `gamma_eff` into each downstream input projection `W` and rotate input
  columns right by `Q`: `W' = (W * diag(gamma_eff)) @ Q`, and neutralize the
  norm weight to `1.0 - norm_offset` (`0.0` for Qwen3.5).
  Then `(rms(x) @ Q) @ (W')^T = rms(x) @ Q @ Q^T @ diag(gamma_eff) @ W^T = y`.
- Attention / GDN / MLP output projections feeding residual adds:
  `W_o' = Q^T @ W_o` (so `z @ (W_o')^T = (z @ W_o^T) @ Q`).
- Final RMSNorm + LM head: fold `model.norm` into `lm_head.weight` and rotate
  input columns right by `Q`, neutralizing `model.norm.weight` to `0.0`.

Pure-Python stdlib helpers work with zero third-party imports (`backend="stdlib"`).
When `backend="auto"` and `numpy` is installed, `numpy` is imported lazily at
call time for vectorized FP32 Walsh-Hadamard transforms.

Expected failures are `HadamardError`; malformed input raises nothing else.
"""

from __future__ import annotations

import hashlib
import importlib
import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .profile import text_config_of
from .quantize import BF16_ITEM_BYTES, bf16_u16_to_f32, f32_to_bf16_u16
from .reader import SourceHeader, read_payload

DEFAULT_BLOCK_SIZE = 128
DEFAULT_SEED = 0
QWEN3_5_NORM_OFFSET = 1.0

VISION_PREFIX = "model.visual."
VISION_MERGER_WEIGHT_KEY = "model.visual.merger.linear_fc2.weight"
VISION_MERGER_BIAS_KEY = "model.visual.merger.linear_fc2.bias"


class HadamardError(Exception):
    """Offline R1 Hadamard rotation failed or was refused by a safety guard."""


@dataclass(frozen=True)
class HadamardPlan:
    """Per-tensor R1 Hadamard rotation and norm-folding plan for conversion."""

    hidden_size: int
    block_size: int
    seed: int
    signs: tuple[float, ...]
    norm_offset: float
    transforms: dict[str, str]
    norm_gammas: dict[str, tuple[float, ...]]
    summary: dict


def validate_block_size(block_size: int, hidden_size: int) -> None:
    """Verify `block_size` is a power of two >= 2 dividing `hidden_size`."""
    if isinstance(block_size, bool) or not isinstance(block_size, int):
        raise HadamardError(
            f"Hadamard block_size must be an integer, got {block_size!r}"
        )
    if block_size < 2 or (block_size & (block_size - 1)) != 0:
        raise HadamardError(
            f"Hadamard block_size must be a power of 2 >= 2, got {block_size}"
        )
    if isinstance(hidden_size, bool) or not isinstance(hidden_size, int) or hidden_size <= 0:
        raise HadamardError(f"invalid hidden_size for Hadamard rotation: {hidden_size!r}")
    if hidden_size % block_size != 0:
        raise HadamardError(
            f"hidden_size {hidden_size} is not divisible by Hadamard "
            f"block_size {block_size}"
        )


def rademacher_signs(hidden_size: int, *, seed: int = DEFAULT_SEED) -> tuple[float, ...]:
    """Generate deterministic Rademacher (+1.0 / -1.0) signs of length `hidden_size`."""
    if isinstance(hidden_size, bool) or not isinstance(hidden_size, int) or hidden_size <= 0:
        raise HadamardError(f"hidden_size must be positive, got {hidden_size!r}")
    signs: list[float] = []
    chunk = 0
    while len(signs) < hidden_size:
        digest = hashlib.sha256(
            f"genie-hadamard-r1-v1:{seed}:{chunk}".encode("ascii")
        ).digest()
        for byte in digest:
            for bit in range(8):
                signs.append(1.0 if ((byte >> bit) & 1) else -1.0)
                if len(signs) == hidden_size:
                    return tuple(signs)
        chunk += 1
    return tuple(signs)


def fwht_normalized_inplace(values: list[float]) -> None:
    """Apply normalized Sylvester Walsh-Hadamard transform `H_n / sqrt(n)` in-place."""
    n = len(values)
    if n < 2 or (n & (n - 1)) != 0:
        raise HadamardError(f"FWHT length must be a power of 2 >= 2, got {n}")
    h = 1
    while h < n:
        step = h * 2
        for i in range(0, n, step):
            for j in range(i, i + h):
                u = values[j]
                v = values[j + h]
                values[j] = u + v
                values[j + h] = u - v
        h = step
    inv_sqrt = 1.0 / math.sqrt(n)
    for i in range(n):
        values[i] *= inv_sqrt


def apply_q_vector(
    vec: Sequence[float],
    block_size: int,
    signs: Sequence[float],
) -> list[float]:
    """Compute `v @ Q` where `Q = diag(signs) @ (I x H_B / sqrt(B))`."""
    n = len(vec)
    validate_block_size(block_size, n)
    if len(signs) != n:
        raise HadamardError(
            f"signs length {len(signs)} does not match vector length {n}"
        )
    out: list[float] = []
    for start in range(0, n, block_size):
        block = [
            float(vec[start + k]) * float(signs[start + k])
            for k in range(block_size)
        ]
        fwht_normalized_inplace(block)
        out.extend(block)
    return out


def apply_q_right_rows(
    rows: Sequence[Sequence[float]],
    block_size: int,
    signs: Sequence[float],
    *,
    pre_scales: Sequence[float] | None = None,
) -> list[list[float]]:
    """Compute `(W * diag(pre_scales)) @ Q` for 2D rows `[out_features, hidden_size]`."""
    if not rows:
        return []
    width = len(rows[0])
    validate_block_size(block_size, width)
    if len(signs) != width:
        raise HadamardError(
            f"signs length {len(signs)} does not match row width {width}"
        )
    if pre_scales is not None and len(pre_scales) != width:
        raise HadamardError(
            f"pre_scales length {len(pre_scales)} does not match row width {width}"
        )
    combined = (
        [float(pre_scales[c]) * float(signs[c]) for c in range(width)]
        if pre_scales is not None
        else [float(signs[c]) for c in range(width)]
    )
    out: list[list[float]] = []
    for row in rows:
        if len(row) != width:
            raise HadamardError("all rows must share the same width")
        rotated_row: list[float] = []
        for start in range(0, width, block_size):
            block = [
                float(row[start + k]) * combined[start + k]
                for k in range(block_size)
            ]
            fwht_normalized_inplace(block)
            rotated_row.extend(block)
        out.append(rotated_row)
    return out


def apply_qt_left_rows(
    rows: Sequence[Sequence[float]],
    block_size: int,
    signs: Sequence[float],
    *,
    row_offset: int = 0,
) -> list[list[float]]:
    """Compute `Q^T @ W` for a row-aligned slice `[block_rows, in_features]`.

    Because `Q = diag(signs) @ H_block` is block-diagonal with block size `B`,
    `Q^T = H_block @ diag(signs)` operates independently on each contiguous
    group of `B` rows.
    """
    n_rows = len(rows)
    if n_rows == 0:
        return []
    if row_offset < 0 or row_offset % block_size != 0:
        raise HadamardError(
            f"row_offset {row_offset} must be a non-negative multiple of "
            f"block_size {block_size}"
        )
    if n_rows % block_size != 0:
        raise HadamardError(
            f"row count {n_rows} must be a multiple of block_size {block_size}"
        )
    if row_offset + n_rows > len(signs):
        raise HadamardError(
            f"row slice [{row_offset}:{row_offset + n_rows}] exceeds signs "
            f"length {len(signs)}"
        )
    in_features = len(rows[0])
    if any(len(r) != in_features for r in rows):
        raise HadamardError("all rows must share the same width")

    out = [[0.0] * in_features for _ in range(n_rows)]
    for b_start in range(0, n_rows, block_size):
        s_base = row_offset + b_start
        for col in range(in_features):
            col_block = [
                float(rows[b_start + k][col]) * float(signs[s_base + k])
                for k in range(block_size)
            ]
            fwht_normalized_inplace(col_block)
            for k in range(block_size):
                out[b_start + k][col] = col_block[k]
    return out


def _try_load_numpy(backend: str):
    if backend == "stdlib":
        return None
    if backend not in ("auto", "mlx", "numpy"):
        raise HadamardError(f"unknown Hadamard backend '{backend}'")
    try:
        return importlib.import_module("numpy")
    except ImportError:
        if backend == "numpy":
            raise HadamardError("numpy backend requested but numpy is not installed") from None
        return None


def _bf16_bytes_to_f32_np(np, payload: bytes | bytearray | memoryview, shape: tuple[int, ...]):
    u16 = np.frombuffer(payload, dtype="<u2").reshape(shape)
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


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


def _fwht_last_axis_np(np, arr):
    """Vectorized normalized FWHT along the last axis of `arr` (shape `[..., B]`)."""
    n = arr.shape[-1]
    x = arr.astype(np.float32, copy=True)
    h = 1
    while h < n:
        x = x.reshape(*x.shape[:-1], n // (2 * h), 2, h)
        a = x[..., 0, :]
        b = x[..., 1, :]
        x = np.stack((a + b, a - b), axis=-2).reshape(*arr.shape)
        h *= 2
    x *= np.float32(1.0 / math.sqrt(n))
    return x


def rotate_columns_bf16_payload(
    payload: bytes | bytearray | memoryview,
    shape: tuple[int, int],
    *,
    block_size: int,
    signs: Sequence[float],
    pre_scales: Sequence[float] | None = None,
    backend: str = "auto",
) -> bytes:
    """Compute `(W * diag(pre_scales)) @ Q` on a `[rows, hidden_size]` BF16 payload."""
    rows, cols = shape
    validate_block_size(block_size, cols)
    expected = rows * cols * BF16_ITEM_BYTES
    if len(payload) != expected:
        raise HadamardError(
            f"BF16 payload holds {len(payload)} bytes, expected {expected} for shape {list(shape)}"
        )
    if len(signs) != cols:
        raise HadamardError(
            f"signs length {len(signs)} does not match columns {cols}"
        )
    if pre_scales is not None and len(pre_scales) != cols:
        raise HadamardError(
            f"pre_scales length {len(pre_scales)} does not match columns {cols}"
        )
    if rows == 0:
        return b""

    np = _try_load_numpy(backend)
    if np is not None:
        mat = _bf16_bytes_to_f32_np(np, payload, (rows, cols))
        scale = np.asarray(signs, dtype=np.float32)
        if pre_scales is not None:
            scale = scale * np.asarray(pre_scales, dtype=np.float32)
        scaled = (mat * scale[None, :]).reshape(rows, cols // block_size, block_size)
        rotated = _fwht_last_axis_np(np, scaled).reshape(rows, cols)
        return _f32_np_to_bf16_bytes(np, rotated)

    u16_all = struct.unpack(f"<{rows * cols}H", payload)
    combined = (
        [float(pre_scales[c]) * float(signs[c]) for c in range(cols)]
        if pre_scales is not None
        else [float(signs[c]) for c in range(cols)]
    )
    out_u16: list[int] = [0] * (rows * cols)
    for r in range(rows):
        base = r * cols
        for start in range(0, cols, block_size):
            block = [
                bf16_u16_to_f32(u16_all[base + start + k]) * combined[start + k]
                for k in range(block_size)
            ]
            fwht_normalized_inplace(block)
            for k in range(block_size):
                out_u16[base + start + k] = f32_to_bf16_u16(block[k])
    return struct.pack(f"<{len(out_u16)}H", *out_u16)


def rotate_rows_bf16_payload(
    payload: bytes | bytearray | memoryview,
    shape: tuple[int, int],
    *,
    block_size: int,
    signs: Sequence[float],
    row_offset: int = 0,
    backend: str = "auto",
) -> bytes:
    """Compute `Q^T @ W` on a row-aligned `[rows, in_features]` BF16 payload."""
    rows, cols = shape
    if row_offset < 0 or row_offset % block_size != 0:
        raise HadamardError(
            f"row_offset {row_offset} must be a non-negative multiple of "
            f"block_size {block_size}"
        )
    if rows % block_size != 0:
        raise HadamardError(
            f"row count {rows} must be a multiple of block_size {block_size}"
        )
    expected = rows * cols * BF16_ITEM_BYTES
    if len(payload) != expected:
        raise HadamardError(
            f"BF16 payload holds {len(payload)} bytes, expected {expected} for shape {list(shape)}"
        )
    if row_offset + rows > len(signs):
        raise HadamardError(
            f"row slice [{row_offset}:{row_offset + rows}] exceeds signs length {len(signs)}"
        )
    if rows == 0:
        return b""

    np = _try_load_numpy(backend)
    if np is not None:
        mat = _bf16_bytes_to_f32_np(np, payload, (rows, cols))
        s_slice = np.asarray(signs[row_offset : row_offset + rows], dtype=np.float32)
        scaled = (mat * s_slice[:, None]).reshape(rows // block_size, block_size, cols)
        # Transpose so block_size is the last axis for _fwht_last_axis_np, then restore.
        transposed = np.transpose(scaled, (0, 2, 1))
        rotated_t = _fwht_last_axis_np(np, transposed)
        rotated = np.transpose(rotated_t, (0, 2, 1)).reshape(rows, cols)
        return _f32_np_to_bf16_bytes(np, rotated)

    u16_all = struct.unpack(f"<{rows * cols}H", payload)
    out_u16: list[int] = [0] * (rows * cols)
    for b_start in range(0, rows, block_size):
        s_base = row_offset + b_start
        for col in range(cols):
            col_block = [
                bf16_u16_to_f32(u16_all[(b_start + k) * cols + col])
                * float(signs[s_base + k])
                for k in range(block_size)
            ]
            fwht_normalized_inplace(col_block)
            for k in range(block_size):
                out_u16[(b_start + k) * cols + col] = f32_to_bf16_u16(col_block[k])
    return struct.pack(f"<{len(out_u16)}H", *out_u16)


def rotate_vector_payload(
    payload: bytes | bytearray | memoryview,
    *,
    dtype: str,
    block_size: int,
    signs: Sequence[float],
    backend: str = "auto",
) -> bytes:
    """Compute `b @ Q` on a 1D BF16 or F32 vector payload of length `hidden_size`."""
    if dtype == "BF16":
        n = len(payload) // BF16_ITEM_BYTES
        if len(payload) != n * BF16_ITEM_BYTES:
            raise HadamardError(f"BF16 vector payload length {len(payload)} is not even")
        return rotate_columns_bf16_payload(
            payload, (1, n), block_size=block_size, signs=signs, backend=backend
        )
    if dtype == "F32":
        if len(payload) % 4 != 0:
            raise HadamardError(f"F32 vector payload length {len(payload)} is not divisible by 4")
        n = len(payload) // 4
        vals = struct.unpack(f"<{n}f", payload)
        rotated = apply_q_vector(vals, block_size, signs)
        return struct.pack(f"<{n}f", *rotated)
    raise HadamardError(f"unsupported dtype '{dtype}' for 1D Hadamard vector rotation")


def neutral_norm_payload(
    length: int,
    *,
    dtype: str = "BF16",
    norm_offset: float = QWEN3_5_NORM_OFFSET,
) -> bytes:
    """Return neutral RMSNorm stored bytes (`value + norm_offset == 1.0`)."""
    neutral = 1.0 - norm_offset
    if dtype == "BF16":
        u16 = f32_to_bf16_u16(neutral)
        return struct.pack(f"<{length}H", *([u16] * length))
    if dtype == "F32":
        return struct.pack(f"<{length}f", *([neutral] * length))
    raise HadamardError(f"unsupported norm dtype '{dtype}' for Hadamard neutralization")


def _read_norm_f32(
    source_dir: Path,
    weight_map: dict[str, str],
    headers: dict[str, SourceHeader],
    key: str,
    hidden_size: int,
) -> tuple[float, ...]:
    shard_name = weight_map[key]
    header = headers[shard_name]
    entry = header.entry(key)
    if entry.shape != (hidden_size,):
        raise HadamardError(
            f"norm tensor '{key}' has shape {list(entry.shape)}, expected [{hidden_size}]"
        )
    raw = read_payload(source_dir / shard_name, header, entry)
    if entry.dtype == "BF16":
        u16s = struct.unpack(f"<{hidden_size}H", raw)
        return tuple(bf16_u16_to_f32(u) for u in u16s)
    if entry.dtype == "F32":
        return struct.unpack(f"<{hidden_size}f", raw)
    raise HadamardError(
        f"norm tensor '{key}' has unsupported dtype '{entry.dtype}'; expected BF16 or F32"
    )


def build_hadamard_plan(
    source_dir: Path,
    config: dict,
    weight_map: dict[str, str],
    headers: dict[str, SourceHeader],
    all_keys: Sequence[str],
    *,
    block_size: int = DEFAULT_BLOCK_SIZE,
    seed: int = DEFAULT_SEED,
    norm_offset: float = QWEN3_5_NORM_OFFSET,
) -> HadamardPlan:
    """Construct and validate the exact R1 Hadamard plan for a checkpoint.

    Reads only the small 1D RMSNorm tensors (across any shard split) to build
    effective gamma vectors for norm folding, and enforces safety guards for:
    - `hidden_size % block_size == 0`
    - `tie_word_embeddings == true` with non-neutral final norm
    - VLM vision merger output projection presence & shape
    """
    text_cfg = text_config_of(config)
    hidden_size = int(text_cfg["hidden_size"])
    num_layers = int(text_cfg["num_hidden_layers"])
    tie_word_embeddings = bool(text_cfg.get("tie_word_embeddings", False))
    validate_block_size(block_size, hidden_size)

    key_set = set(all_keys)

    if "model.language_model.norm.weight" in key_set:
        model_prefix = "model.language_model."
    elif "model.norm.weight" in key_set:
        model_prefix = "model."
    else:
        raise HadamardError(
            "cannot locate final RMSNorm weight "
            "('model.language_model.norm.weight' or 'model.norm.weight')"
        )

    final_norm_key = f"{model_prefix}norm.weight"
    embed_key = f"{model_prefix}embed_tokens.weight"
    if embed_key not in key_set:
        raise HadamardError(f"missing embedding weight '{embed_key}'")
    embed_entry = headers[weight_map[embed_key]].entry(embed_key)
    if len(embed_entry.shape) != 2 or embed_entry.shape[1] != hidden_size:
        raise HadamardError(
            f"'{embed_key}' has shape {list(embed_entry.shape)}, expected [vocab, {hidden_size}]"
        )

    transforms: dict[str, str] = {}
    norm_gammas: dict[str, tuple[float, ...]] = {}

    final_stored = _read_norm_f32(
        source_dir, weight_map, headers, final_norm_key, hidden_size
    )
    final_gamma = tuple(v + norm_offset for v in final_stored)
    is_final_neutral = all(abs(g - 1.0) <= 1e-6 for g in final_gamma)

    if tie_word_embeddings:
        if not is_final_neutral:
            raise HadamardError(
                "cannot apply --hadamard when tie_word_embeddings=true and "
                f"'{final_norm_key}' is non-neutral; folding the final norm "
                "into a tied embedding/lm_head weight would corrupt input embeddings"
            )
        transforms[embed_key] = "col_rotate"
        transforms[final_norm_key] = "neutralize_norm"
        if "lm_head.weight" in key_set:
            lm_entry = headers[weight_map["lm_head.weight"]].entry("lm_head.weight")
            if len(lm_entry.shape) != 2 or lm_entry.shape[1] != hidden_size:
                raise HadamardError(
                    f"'lm_head.weight' has shape {list(lm_entry.shape)}, "
                    f"expected [vocab, {hidden_size}]"
                )
            transforms["lm_head.weight"] = "col_rotate"
    else:
        if "lm_head.weight" not in key_set:
            raise HadamardError(
                "missing 'lm_head.weight' while tie_word_embeddings=false"
            )
        lm_entry = headers[weight_map["lm_head.weight"]].entry("lm_head.weight")
        if len(lm_entry.shape) != 2 or lm_entry.shape[1] != hidden_size:
            raise HadamardError(
                f"'lm_head.weight' has shape {list(lm_entry.shape)}, "
                f"expected [vocab, {hidden_size}]"
            )
        transforms[embed_key] = "col_rotate"
        transforms[final_norm_key] = "neutralize_norm"
        transforms["lm_head.weight"] = "col_rotate"
        norm_gammas["lm_head.weight"] = final_gamma

    for idx in range(num_layers):
        layer = f"{model_prefix}layers.{idx}."
        in_norm = f"{layer}input_layernorm.weight"
        if in_norm in key_set:
            in_stored = _read_norm_f32(
                source_dir, weight_map, headers, in_norm, hidden_size
            )
            in_gamma = tuple(v + norm_offset for v in in_stored)
            transforms[in_norm] = "neutralize_norm"
            for proj in (
                f"{layer}self_attn.q_proj.weight",
                f"{layer}self_attn.k_proj.weight",
                f"{layer}self_attn.v_proj.weight",
                f"{layer}linear_attn.in_proj_qkv.weight",
                f"{layer}linear_attn.in_proj_z.weight",
                f"{layer}linear_attn.in_proj_a.weight",
                f"{layer}linear_attn.in_proj_b.weight",
            ):
                if proj in key_set:
                    entry = headers[weight_map[proj]].entry(proj)
                    if len(entry.shape) != 2 or entry.shape[1] != hidden_size:
                        raise HadamardError(
                            f"'{proj}' has shape {list(entry.shape)}, expected [out, {hidden_size}]"
                        )
                    transforms[proj] = "col_rotate"
                    norm_gammas[proj] = in_gamma

        for out_proj in (
            f"{layer}self_attn.o_proj.weight",
            f"{layer}linear_attn.out_proj.weight",
        ):
            if out_proj in key_set:
                entry = headers[weight_map[out_proj]].entry(out_proj)
                if len(entry.shape) != 2 or entry.shape[0] != hidden_size:
                    raise HadamardError(
                        f"'{out_proj}' has shape {list(entry.shape)}, expected [{hidden_size}, in]"
                    )
                transforms[out_proj] = "row_rotate"
                bias_key = out_proj[: -len(".weight")] + ".bias"
                if bias_key in key_set:
                    b_entry = headers[weight_map[bias_key]].entry(bias_key)
                    if b_entry.shape != (hidden_size,):
                        raise HadamardError(
                            f"'{bias_key}' has shape {list(b_entry.shape)}, expected [{hidden_size}]"
                        )
                    transforms[bias_key] = "vec_rotate"

        post_norm = f"{layer}post_attention_layernorm.weight"
        if post_norm in key_set:
            post_stored = _read_norm_f32(
                source_dir, weight_map, headers, post_norm, hidden_size
            )
            post_gamma = tuple(v + norm_offset for v in post_stored)
            transforms[post_norm] = "neutralize_norm"
            for mlp_in in (
                f"{layer}mlp.gate_proj.weight",
                f"{layer}mlp.up_proj.weight",
            ):
                if mlp_in in key_set:
                    entry = headers[weight_map[mlp_in]].entry(mlp_in)
                    if len(entry.shape) != 2 or entry.shape[1] != hidden_size:
                        raise HadamardError(
                            f"'{mlp_in}' has shape {list(entry.shape)}, expected [out, {hidden_size}]"
                        )
                    transforms[mlp_in] = "col_rotate"
                    norm_gammas[mlp_in] = post_gamma

        down_proj = f"{layer}mlp.down_proj.weight"
        if down_proj in key_set:
            entry = headers[weight_map[down_proj]].entry(down_proj)
            if len(entry.shape) != 2 or entry.shape[0] != hidden_size:
                raise HadamardError(
                    f"'{down_proj}' has shape {list(entry.shape)}, expected [{hidden_size}, in]"
                )
            transforms[down_proj] = "row_rotate"
            down_bias = f"{layer}mlp.down_proj.bias"
            if down_bias in key_set:
                b_entry = headers[weight_map[down_bias]].entry(down_bias)
                if b_entry.shape != (hidden_size,):
                    raise HadamardError(
                        f"'{down_bias}' has shape {list(b_entry.shape)}, expected [{hidden_size}]"
                    )
                transforms[down_bias] = "vec_rotate"

    # Guard VLM checkpoints: vision merger output enters the residual stream
    # directly, so its final projection must be rotated by Q^T (and bias by Q).
    visual_keys = [k for k in key_set if k.startswith(VISION_PREFIX)]
    if visual_keys:
        if VISION_MERGER_WEIGHT_KEY not in key_set:
            raise HadamardError(
                f"VLM checkpoint has vision tensors but is missing "
                f"'{VISION_MERGER_WEIGHT_KEY}' required to rotate vision "
                "embeddings into the Hadamard residual stream"
            )
        extra_mergers = sorted(
            k
            for k in visual_keys
            if "merger" in k
            and k.endswith("linear_fc2.weight")
            and k != VISION_MERGER_WEIGHT_KEY
        )
        if extra_mergers:
            raise HadamardError(
                f"unrecognized vision merger output projection '{extra_mergers[0]}'; "
                "cannot guarantee residual-stream Hadamard invariance"
            )
        m_entry = headers[weight_map[VISION_MERGER_WEIGHT_KEY]].entry(
            VISION_MERGER_WEIGHT_KEY
        )
        if len(m_entry.shape) != 2 or m_entry.shape[0] != hidden_size:
            raise HadamardError(
                f"'{VISION_MERGER_WEIGHT_KEY}' has shape {list(m_entry.shape)}, "
                f"expected [{hidden_size}, in]"
            )
        transforms[VISION_MERGER_WEIGHT_KEY] = "row_rotate"
        if VISION_MERGER_BIAS_KEY in key_set:
            mb_entry = headers[weight_map[VISION_MERGER_BIAS_KEY]].entry(
                VISION_MERGER_BIAS_KEY
            )
            if mb_entry.shape != (hidden_size,):
                raise HadamardError(
                    f"'{VISION_MERGER_BIAS_KEY}' has shape {list(mb_entry.shape)}, "
                    f"expected [{hidden_size}]"
                )
            transforms[VISION_MERGER_BIAS_KEY] = "vec_rotate"

    signs = rademacher_signs(hidden_size, seed=seed)
    n_col = sum(1 for v in transforms.values() if v == "col_rotate")
    n_row = sum(1 for v in transforms.values() if v == "row_rotate")
    n_vec = sum(1 for v in transforms.values() if v == "vec_rotate")
    n_norm = sum(1 for v in transforms.values() if v == "neutralize_norm")

    return HadamardPlan(
        hidden_size=hidden_size,
        block_size=block_size,
        seed=seed,
        signs=signs,
        norm_offset=norm_offset,
        transforms=transforms,
        norm_gammas=norm_gammas,
        summary={
            "block_size": block_size,
            "seed": seed,
            "col_rotated": n_col,
            "row_rotated": n_row,
            "vec_rotated": n_vec,
            "neutralized_norms": n_norm,
        },
    )
