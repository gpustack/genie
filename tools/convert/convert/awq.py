"""Offline AWQ activation-aware weight quantization and equivalent scale folding.

AWQ searches per-input-channel scaling factors `s = s_x^alpha` (normalized so
`sqrt(max(s) * min(s)) == 1`, with `alpha` grid-searched over `[0.0, 1.0]`) to
minimize activation-weighted quantized reconstruction error:

    W_scaled = W * diag(s)
    W_hat    = dequant(quant(W_scaled)) / diag(s)

To preserve exact mathematical equivalence with zero extra runtime ops, `s` is
folded into the upstream RMSNorm weights (`g_new = g / s`) while `s` is folded
into the downstream linear projection weights (`W_new = W * s`) prior to
quantization. For Qwen3.5 RMSNorm weights stored with CF-8 `norm_offset = 1.0`
(`g = w_stored + 1.0`), the folded stored weight is:

    w_stored_new = (w_stored + 1.0) / s - 1.0

Pure-Python math helpers (`compute_awq_scales`, `fold_awq_scales_into_norm`,
`apply_awq_scale_to_bf16_payload`) use stdlib only so unit tests verify AWQ
invariance and MSE reduction deterministically without any third-party package.
Full-model activation collection (`collect_awq_scales_mlx`) lazily imports
`mlx` and `mlx_lm` only when `--method awq` is requested.
"""

from __future__ import annotations

import importlib
import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .quantize import (
    bf16_u16_to_f32,
    dequantize_block_stdlib,
    f32_to_bf16_u16,
    quantize_block_stdlib,
)

SCALE_EPS = 1e-6
SCALE_MIN = 1e-4
SCALE_MAX = 1e4


class AwqError(Exception):
    """Offline AWQ calibration or scale folding failed."""


@dataclass(frozen=True)
class AwqScaleResult:
    """Result of AWQ alpha grid search on one weight matrix or group."""

    scales: tuple[float, ...]
    best_alpha: float
    baseline_mse: float
    best_mse: float


@dataclass(frozen=True)
class AwqPlan:
    """Per-tensor AWQ scale folding plan consumed by the conversion drive."""

    norm_scales: dict[str, tuple[float, ...]]
    weight_scales: dict[str, tuple[float, ...]]
    norm_offset: float = 1.0
    summary: dict | None = None


def _normalize_scales(raw: Sequence[float]) -> list[float]:
    clamped = [max(SCALE_EPS, abs(float(v))) for v in raw]
    lo = min(clamped)
    hi = max(clamped)
    denom = math.sqrt(lo * hi)
    if denom <= 0.0 or not math.isfinite(denom):
        return [1.0] * len(clamped)
    return [
        max(SCALE_MIN, min(SCALE_MAX, v / denom))
        for v in clamped
    ]


def _encode_rows_bf16(rows: Sequence[Sequence[float]]) -> bytes:
    u16s: list[int] = []
    for row in rows:
        for val in row:
            u16s.append(f32_to_bf16_u16(float(val)))
    return struct.pack(f"<{len(u16s)}H", *u16s)


def compute_awq_scales(
    weights_rows: Sequence[Sequence[float]],
    act_scales: Sequence[float],
    *,
    group_size: int = 64,
    bits: int = 4,
    n_grid: int = 20,
    activations: Sequence[Sequence[float]] | None = None,
) -> AwqScaleResult:
    """Grid-search AWQ channel scales `s = s_x^alpha` in pure Python stdlib.

    `weights_rows` has shape `[out_features, in_features]` and `act_scales`
    has length `in_features` (`mean(|x_j|)` per input channel). When
    `activations` (`[n_tokens, in_features]`) is supplied, evaluates exact
    output MSE `mean((X @ W^T - X @ W_eff^T)^2)`; otherwise evaluates the
    diagonal activation-weighted reconstruction MSE
    `mean(((W[r, c] - W_eff[r, c]) * s_x[c])^2)`.

    Because `alpha = 0.0` corresponds to uniform unit scales (plain RTN),
    `best_mse <= baseline_mse` holds by construction.
    """
    if not weights_rows:
        raise AwqError("weights_rows must be non-empty")
    out_features = len(weights_rows)
    in_features = len(weights_rows[0])
    if any(len(row) != in_features for row in weights_rows):
        raise AwqError("all rows in weights_rows must share the same width")
    if len(act_scales) != in_features:
        raise AwqError(
            f"act_scales length {len(act_scales)} does not match "
            f"in_features {in_features}"
        )
    if n_grid < 1:
        raise AwqError(f"n_grid must be >= 1, got {n_grid}")

    s_x = [max(SCALE_EPS, abs(float(v))) for v in act_scales]
    payload = _encode_rows_bf16(weights_rows)
    # Reference BF16 weights for fair comparison against BF16 input.
    ref_rows = [
        [bf16_u16_to_f32(f32_to_bf16_u16(float(v))) for v in row]
        for row in weights_rows
    ]

    ref_outputs: list[list[float]] | None = None
    if activations is not None:
        if not activations:
            raise AwqError("activations must be non-empty when provided")
        ref_outputs = []
        for x in activations:
            if len(x) != in_features:
                raise AwqError(
                    f"activation width {len(x)} does not match in_features {in_features}"
                )
            ref_outputs.append(
                [
                    sum(x[c] * ref_rows[r][c] for c in range(in_features))
                    for r in range(out_features)
                ]
            )

    def _eval_scales(scales: Sequence[float]) -> float:
        packed, q_scales, q_biases = quantize_block_stdlib(
            payload,
            (out_features, in_features),
            group_size=group_size,
            bits=bits,
            pre_scales=scales,
        )
        deq_flat = dequantize_block_stdlib(
            packed,
            q_scales,
            q_biases,
            (out_features, in_features),
            group_size=group_size,
            bits=bits,
        )
        inv_s = [1.0 / sc for sc in scales]
        if activations is not None and ref_outputs is not None:
            total_sq = 0.0
            count = 0
            for t_idx, x in enumerate(activations):
                ref_y = ref_outputs[t_idx]
                for r in range(out_features):
                    base = r * in_features
                    y_hat = 0.0
                    for c in range(in_features):
                        y_hat += x[c] * (deq_flat[base + c] * inv_s[c])
                    diff = ref_y[r] - y_hat
                    total_sq += diff * diff
                    count += 1
            return total_sq / max(1, count)

        total_sq = 0.0
        for r in range(out_features):
            base = r * in_features
            ref_r = ref_rows[r]
            for c in range(in_features):
                w_eff = deq_flat[base + c] * inv_s[c]
                diff = (ref_r[c] - w_eff) * s_x[c]
                total_sq += diff * diff
        return total_sq / (out_features * in_features)

    unit = [1.0] * in_features
    baseline_mse = _eval_scales(unit)
    best_alpha = 0.0
    best_scales = unit
    best_mse = baseline_mse

    for step in range(1, n_grid + 1):
        alpha = step / n_grid
        candidate = _normalize_scales([v ** alpha for v in s_x])
        mse = _eval_scales(candidate)
        if mse < best_mse:
            best_mse = mse
            best_alpha = alpha
            best_scales = candidate

    return AwqScaleResult(
        scales=tuple(best_scales),
        best_alpha=best_alpha,
        baseline_mse=baseline_mse,
        best_mse=best_mse,
    )


def fold_awq_scales_into_norm(
    norm_weights: Sequence[float],
    scales: Sequence[float],
    *,
    norm_offset: float = 0.0,
) -> list[float]:
    """Fold inverse AWQ channel scales `1 / s` into an upstream RMSNorm weight.

    With `norm_offset = 1.0` (Qwen3.5 CF-8 load transform `g = w + 1.0`),
    computes `w_new = (w + norm_offset) / s - norm_offset` so that
    `(w_new + norm_offset) * (W * s)^T == (w + norm_offset) * W^T`.
    """
    if len(norm_weights) != len(scales):
        raise AwqError(
            f"norm weight length {len(norm_weights)} does not match "
            f"scales length {len(scales)}"
        )
    folded: list[float] = []
    for w, s in zip(norm_weights, scales):
        if s == 0.0 or not math.isfinite(s):
            raise AwqError(f"invalid AWQ scale value: {s}")
        folded.append((float(w) + norm_offset) / float(s) - norm_offset)
    return folded


def apply_awq_scale_to_bf16_payload(
    payload: bytes | bytearray,
    scales: Sequence[float],
    *,
    inverse: bool = False,
    norm_offset: float = 0.0,
) -> bytes:
    """Scale a 1D BF16 norm payload (or 2D BF16 weight rows) by `scales`."""
    if len(payload) % 2 != 0:
        raise AwqError(f"BF16 payload byte count {len(payload)} is not even")
    count = len(payload) // 2
    width = len(scales)
    if width == 0 or count % width != 0:
        raise AwqError(
            f"BF16 element count {count} is not divisible by scales width {width}"
        )
    u16_in = struct.unpack(f"<{count}H", payload)
    u16_out = [0] * count
    if inverse:
        for i, raw in enumerate(u16_in):
            col = i % width
            s = float(scales[col])
            if s == 0.0 or not math.isfinite(s):
                raise AwqError(f"invalid AWQ scale value: {s}")
            val = (bf16_u16_to_f32(raw) + norm_offset) / s - norm_offset
            u16_out[i] = f32_to_bf16_u16(val)
    else:
        for i, raw in enumerate(u16_in):
            col = i % width
            val = bf16_u16_to_f32(raw) * float(scales[col])
            u16_out[i] = f32_to_bf16_u16(val)
    return struct.pack(f"<{count}H", *u16_out)


def _layer_projection_groups(
    keys: Sequence[str], num_layers: int
) -> list[tuple[str, tuple[str, ...]]]:
    """Return `(norm_key, downstream_linear_keys)` pairs for Qwen3.5 layers."""
    key_set = set(keys)
    groups: list[tuple[str, tuple[str, ...]]] = []
    for prefix in ("model.language_model.layers.", "model.layers."):
        for idx in range(num_layers):
            layer = f"{prefix}{idx}."
            in_norm = f"{layer}input_layernorm.weight"
            if in_norm in key_set:
                attn_targets = tuple(
                    k
                    for k in (
                        f"{layer}self_attn.q_proj.weight",
                        f"{layer}self_attn.k_proj.weight",
                        f"{layer}self_attn.v_proj.weight",
                        f"{layer}self_attn.gate_proj.weight",
                        f"{layer}linear_attn.in_proj_qkv.weight",
                        f"{layer}linear_attn.in_proj_z.weight",
                        f"{layer}linear_attn.in_proj_a.weight",
                        f"{layer}linear_attn.in_proj_b.weight",
                    )
                    if k in key_set
                )
                if attn_targets:
                    groups.append((in_norm, attn_targets))

            # Prefer `pre_feedforward_layernorm` when present (e.g. Muse Glimmer);
            # otherwise fall back to `post_attention_layernorm` (e.g. Qwen3.5).
            mlp_norm = (
                f"{layer}pre_feedforward_layernorm.weight"
                if f"{layer}pre_feedforward_layernorm.weight" in key_set
                else f"{layer}post_attention_layernorm.weight"
            )
            if mlp_norm in key_set:
                mlp_targets = tuple(
                    k
                    for k in (
                        f"{layer}mlp.gate_proj.weight",
                        f"{layer}mlp.up_proj.weight",
                    )
                    if k in key_set
                )
                if mlp_targets:
                    groups.append((mlp_norm, mlp_targets))
    return groups


def _import_awq_runtime():
    """Lazily import MLX runtime modules for full-model AWQ calibration."""
    missing: list[str] = []
    loaded: dict[str, object] = {}
    for mod_name, pkg_hint in (
        ("numpy", "numpy"),
        ("mlx.core", "mlx"),
        ("mlx_lm", "mlx-lm"),
    ):
        try:
            loaded[mod_name] = importlib.import_module(mod_name)
        except ImportError:
            missing.append(pkg_hint)
    if missing:
        pkgs = " ".join(missing)
        raise AwqError(
            f"AWQ calibration (--method awq) requires {pkgs}. "
            f"Install with: pip install {pkgs}"
        )
    return loaded["numpy"], loaded["mlx.core"], loaded["mlx_lm"]


def _awq_grid_search_mlx(
    mx,
    np,
    weight_arrays: Sequence[object],
    act_scale_mx,
    bits_list: Sequence[int],
    *,
    group_size: int = 64,
    n_grid: int = 20,
) -> tuple[list[float], float]:
    """Grid-search AWQ `alpha` in MLX across a shared-norm projection group."""
    s_x = mx.maximum(mx.abs(act_scale_mx.astype(mx.float32)), SCALE_EPS)
    best_alpha = 0.0
    best_loss: float | None = None
    best_scales = mx.ones_like(s_x)

    for step in range(n_grid + 1):
        alpha = step / n_grid
        if step == 0:
            scales = mx.ones_like(s_x)
        else:
            raw = mx.power(s_x, alpha)
            denom = mx.sqrt(mx.max(raw) * mx.min(raw))
            scales = mx.clip(raw / mx.maximum(denom, SCALE_EPS), SCALE_MIN, SCALE_MAX)

        inv_scales = 1.0 / scales
        total_loss = mx.array(0.0, dtype=mx.float32)
        for w_bf16, bits in zip(weight_arrays, bits_list):
            w_f32 = w_bf16.astype(mx.float32)
            w_scaled = (w_f32 * scales).astype(mx.bfloat16)
            wq, qs, qb = mx.quantize(
                w_scaled, group_size=group_size, bits=bits, mode="affine"
            )
            w_deq = mx.dequantize(
                wq, qs, qb, group_size=group_size, bits=bits, mode="affine"
            ).astype(mx.float32)
            w_eff = w_deq * inv_scales
            diff = (w_f32 - w_eff) * s_x
            total_loss = total_loss + mx.mean(diff * diff)
        mx.eval(total_loss)
        loss_val = float(total_loss.item())
        if best_loss is None or loss_val < best_loss:
            best_loss = loss_val
            best_alpha = alpha
            best_scales = scales

    mx.eval(best_scales)
    result_scales = [float(x) for x in np.array(best_scales).reshape(-1)]
    mx.clear_cache()
    return result_scales, best_alpha


def collect_awq_scales_mlx(
    source_dir: Path,
    config: dict,
    samples: Sequence[str],
    *,
    seq_len: int = 1024,
    bits_by_key: dict[str, int],
    all_keys: Sequence[str],
    group_size: int = 64,
    n_grid: int = 20,
) -> AwqPlan:
    """Run offline AWQ calibration passes on `source_dir` via MLX.

    Tokenizes `samples` (truncated to `seq_len`), runs forward passes to
    collect mean absolute input-channel activations after each layer's
    `input_layernorm` and `post_attention_layernorm`, grid-searches `alpha`
    per norm-to-projection group, and returns an `AwqPlan` whose scales fold
    inversely into the upstream norm (`norm_offset=1.0`) and forward into
    the downstream linear projections (`pre_scales`).
    """
    if not samples:
        raise AwqError("AWQ calibration requires at least one calibration sample")
    if seq_len <= 0:
        raise AwqError(f"calibration_seq_len must be positive, got {seq_len}")

    np, mx, mlx_lm = _import_awq_runtime()
    from .profile import text_config_of

    text_cfg = text_config_of(config)
    num_layers = int(text_cfg["num_hidden_layers"])
    groups = _layer_projection_groups(all_keys, num_layers)
    if not groups:
        return AwqPlan(
            norm_scales={},
            weight_scales={},
            norm_offset=1.0,
            summary={"groups_calibrated": 0, "samples": len(samples)},
        )

    model, tokenizer = mlx_lm.load(str(source_dir))

    # Locate the transformer layers list on VLM (`language_model.model.layers`)
    # or text-only (`model.layers`) models.
    inner = getattr(model, "language_model", model)
    backbone = getattr(inner, "model", inner)
    layers = getattr(backbone, "layers", None)
    if layers is None:
        raise AwqError("loaded MLX model exposes no '.layers' module list")

    # Wrap each layer's input_layernorm and post_attention_layernorm by replacing
    # the module attribute on `layer` (assigning `norm_mod.__call__` on an
    # instance is bypassed by Python's special-method lookup on `type(obj)`).
    act_sum: dict[tuple[int, str], object] = {}
    act_count: dict[tuple[int, str], int] = {}
    originals: list[tuple[object, str, object]] = []

    class _NormActRecorder:
        def __init__(self, inner_mod: object, layer_idx: int, attr_name: str):
            self._inner = inner_mod
            self._key = (layer_idx, attr_name)

        def __call__(self, *args, **kwargs):
            out = self._inner(*args, **kwargs)
            flat = out.reshape((-1, out.shape[-1])).astype(mx.float32)
            batch_sum = mx.sum(mx.abs(flat), axis=0)
            mx.eval(batch_sum)
            if self._key in act_sum:
                act_sum[self._key] = act_sum[self._key] + batch_sum
            else:
                act_sum[self._key] = batch_sum
            act_count[self._key] = act_count.get(self._key, 0) + int(flat.shape[0])
            return out

        def __getattr__(self, name: str):
            return getattr(self._inner, name)

    try:
        for idx, layer in enumerate(layers):
            for attr in (
                "input_layernorm",
                "pre_feedforward_layernorm",
                "post_attention_layernorm",
            ):
                norm_mod = getattr(layer, attr, None)
                if norm_mod is not None:
                    originals.append((layer, attr, norm_mod))
                    setattr(layer, attr, _NormActRecorder(norm_mod, idx, attr))

        total_samples = len(samples)
        for sample_idx, text in enumerate(samples, start=1):
            token_ids = tokenizer.encode(text)[:seq_len]
            if not token_ids:
                continue
            inp = mx.array([token_ids], dtype=mx.int32)
            out = model(inp)
            mx.eval(out)
            mx.clear_cache()
            if sample_idx % 32 == 0 or sample_idx == total_samples:
                print(
                    f"[awq] collected activations for {sample_idx} of {total_samples} samples",
                    flush=True,
                )
    finally:
        for layer, attr, orig in originals:
            setattr(layer, attr, orig)

    # Extract flat weight dictionary from the loaded model for grid search.
    flat_weights: dict[str, object] = {}
    if hasattr(model, "parameters"):
        mlx_utils = importlib.import_module("mlx.utils")
        for k, v in mlx_utils.tree_flatten(model.parameters()):
            flat_weights[k] = v

    norm_scales: dict[str, tuple[float, ...]] = {}
    weight_scales: dict[str, tuple[float, ...]] = {}
    alphas: list[float] = []

    for norm_key, target_keys in groups:
        parts = norm_key.split(".")
        try:
            layers_pos = parts.index("layers")
            layer_idx = int(parts[layers_pos + 1])
            norm_attr = parts[layers_pos + 2]
        except (ValueError, IndexError):
            continue

        act_key = (layer_idx, norm_attr)
        if act_key not in act_sum or act_count.get(act_key, 0) == 0:
            continue
        mean_abs = act_sum[act_key] / float(act_count[act_key])

        target_arrays: list[object] = []
        target_bits: list[int] = []
        active_keys: list[str] = []
        for tk in target_keys:
            if tk not in bits_by_key:
                continue
            w = flat_weights.get(tk)
            if w is None and tk.startswith("model.language_model."):
                w = flat_weights.get(
                    "language_model.model." + tk[len("model.language_model.") :]
                )
            if w is None and tk.startswith("model.layers."):
                w = flat_weights.get(
                    "model.language_model." + tk[len("model.") :]
                )
            if w is None:
                continue
            target_arrays.append(w)
            target_bits.append(bits_by_key[tk])
            active_keys.append(tk)

        if not target_arrays:
            continue

        scales_list, alpha = _awq_grid_search_mlx(
            mx,
            np,
            target_arrays,
            mean_abs,
            target_bits,
            group_size=group_size,
            n_grid=n_grid,
        )
        scales_tuple = tuple(scales_list)
        norm_scales[norm_key] = scales_tuple
        for tk in active_keys:
            weight_scales[tk] = scales_tuple
        alphas.append(alpha)

    del model
    mx.clear_cache()

    if not alphas:
        raise AwqError(
            f"AWQ calibration collected 0 of {len(groups)} norm groups "
            f"(captured={len(act_sum)}, flat_weights={len(flat_weights)}); "
            "refusing silent RTN fallback"
        )

    mean_alpha = sum(alphas) / len(alphas)
    print(
        f"[awq] grid-searched {len(alphas)} of {len(groups)} norm groups "
        f"(mean_alpha={mean_alpha:.4f})",
        flush=True,
    )
    return AwqPlan(
        norm_scales=norm_scales,
        weight_scales=weight_scales,
        norm_offset=1.0,
        summary={
            "groups_calibrated": len(alphas),
            "samples": len(samples),
            "seq_len": seq_len,
            "mean_alpha": round(mean_alpha, 4),
        },
    )
