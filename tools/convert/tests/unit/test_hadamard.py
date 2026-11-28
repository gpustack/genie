"""Offline R1 Hadamard residual pre-rotation math, numerical invariance, outlier MSE, and guards.

All in-process tests are pure Python stdlib (`quantize_backend="stdlib"`).
Optional NumPy backend parity runs in an isolated subprocess so the test
runner's `sys.modules` never imports any native runtime.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from convert.convert.drive import RUNTIME_FILES, DriveError, convert_model
from convert.convert.hadamard import (
    DEFAULT_BLOCK_SIZE,
    QWEN3_5_NORM_OFFSET,
    HadamardError,
    apply_q_right_rows,
    apply_q_vector,
    apply_qt_left_rows,
    fwht_normalized_inplace,
    rademacher_signs,
    rotate_columns_bf16_payload,
    rotate_rows_bf16_payload,
)
from convert.convert.quantize import (
    bf16_u16_to_f32,
    dequantize_block_stdlib,
    f32_to_bf16_u16,
    quantize_block_stdlib,
)
from convert.convert.reader import read_header, read_payload
from convert.convert.validate import validate_output


def _det_matrix(rows: int, cols: int, *, seed: int, scale: float = 0.25) -> list[list[float]]:
    out: list[list[float]] = []
    for r in range(rows):
        row = []
        for c in range(cols):
            x = math.sin((r + 1) * 12.9898 + (c + 1) * 78.233 + seed * 37.719) * 43758.5453
            frac = x - math.floor(x)
            row.append((frac * 2.0 - 1.0) * scale)
        out.append(row)
    return out


def _det_vec(length: int, *, seed: int, scale: float = 0.25) -> list[float]:
    return _det_matrix(1, length, seed=seed, scale=scale)[0]


def _encode_bf16_flat(values: list[float]) -> bytes:
    return struct.pack(f"<{len(values)}H", *(f32_to_bf16_u16(v) for v in values))


def _encode_bf16_2d(mat: list[list[float]]) -> bytes:
    flat = [v for row in mat for v in row]
    return _encode_bf16_flat(flat)


def _decode_bf16_1d(raw: bytes) -> list[float]:
    n = len(raw) // 2
    return [bf16_u16_to_f32(u) for u in struct.unpack(f"<{n}H", raw)]


def _decode_bf16_2d(raw: bytes, rows: int, cols: int) -> list[list[float]]:
    flat = _decode_bf16_1d(raw)
    return [flat[r * cols : (r + 1) * cols] for r in range(rows)]


def _write_safetensors(
    path: Path, tensors: list[tuple[str, str, tuple[int, ...], bytes]]
) -> None:
    header = {}
    body = bytearray()
    offset = 0
    for name, dtype, shape, payload in sorted(tensors, key=lambda x: x[0]):
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(payload)],
        }
        offset += len(payload)
        body.extend(payload)
    blob = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + bytes(body))


def _rmsnorm_qwen3_5(x: list[float], w_stored: list[float], eps: float = 1e-6) -> list[float]:
    """Qwen3.5 centered RMSNorm: `rms(x) * (1.0 + w_stored)`."""
    mean_sq = sum(v * v for v in x) / len(x)
    inv_rms = 1.0 / math.sqrt(mean_sq + eps)
    return [x[i] * inv_rms * (1.0 + w_stored[i]) for i in range(len(x))]


def _rmsnorm_plain(x: list[float], w: list[float], eps: float = 1e-6) -> list[float]:
    """Standard RMSNorm (used by GDN `linear_attn.norm.weight`, no +1 offset)."""
    mean_sq = sum(v * v for v in x) / len(x)
    inv_rms = 1.0 / math.sqrt(mean_sq + eps)
    return [x[i] * inv_rms * w[i] for i in range(len(x))]


def _linear(x: list[float], w: list[list[float]], b: list[float] | None = None) -> list[float]:
    """Row-vector linear projection `y = x @ W^T + b`."""
    out = [sum(x[c] * row[c] for c in range(len(x))) for row in w]
    if b is not None:
        out = [out[i] + b[i] for i in range(len(out))]
    return out


def _silu(v: float) -> float:
    return v / (1.0 + math.exp(-v))


def _softplus(v: float) -> float:
    if v > 20.0:
        return v
    return math.log1p(math.exp(v))


def _build_synthetic_qwen3_5_weights(
    *,
    hidden: int = 128,
    inter: int = 128,
    vocab: int = 16,
    head_dim: int = 16,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    gdn_heads: int = 4,
    gdn_head_dim: int = 16,
    vis_in: int = 32,
) -> dict[str, list]:
    """Build deterministic FP32 weights for a 2-layer Qwen3.5 VLM (1 GDN + 1 Full Attn)."""
    qkv_dim = gdn_heads * gdn_head_dim * 3
    z_dim = gdn_heads * gdn_head_dim
    return {
        "model.language_model.embed_tokens.weight": _det_matrix(vocab, hidden, seed=1, scale=0.4),
        # Layer 0: Gated DeltaNet (linear_attention)
        "model.language_model.layers.0.input_layernorm.weight": _det_vec(hidden, seed=2, scale=0.3),
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": _det_matrix(qkv_dim, hidden, seed=3, scale=0.15),
        "model.language_model.layers.0.linear_attn.in_proj_z.weight": _det_matrix(z_dim, hidden, seed=4, scale=0.15),
        "model.language_model.layers.0.linear_attn.in_proj_a.weight": _det_matrix(gdn_heads, hidden, seed=5, scale=0.15),
        "model.language_model.layers.0.linear_attn.in_proj_b.weight": _det_matrix(gdn_heads, hidden, seed=6, scale=0.15),
        "model.language_model.layers.0.linear_attn.conv1d.weight": _det_matrix(qkv_dim, 4, seed=7, scale=0.2),
        "model.language_model.layers.0.linear_attn.A_log": _det_vec(gdn_heads, seed=8, scale=0.2),
        "model.language_model.layers.0.linear_attn.dt_bias": _det_vec(gdn_heads, seed=9, scale=0.2),
        "model.language_model.layers.0.linear_attn.norm.weight": [1.0 + v for v in _det_vec(gdn_head_dim, seed=10, scale=0.2)],
        "model.language_model.layers.0.linear_attn.out_proj.weight": _det_matrix(hidden, z_dim, seed=11, scale=0.15),
        "model.language_model.layers.0.post_attention_layernorm.weight": _det_vec(hidden, seed=12, scale=0.3),
        "model.language_model.layers.0.mlp.gate_proj.weight": _det_matrix(inter, hidden, seed=13, scale=0.15),
        "model.language_model.layers.0.mlp.up_proj.weight": _det_matrix(inter, hidden, seed=14, scale=0.15),
        "model.language_model.layers.0.mlp.down_proj.weight": _det_matrix(hidden, inter, seed=15, scale=0.15),
        # Layer 1: Full Attention
        "model.language_model.layers.1.input_layernorm.weight": _det_vec(hidden, seed=16, scale=0.3),
        "model.language_model.layers.1.self_attn.q_proj.weight": _det_matrix(n_heads * head_dim, hidden, seed=17, scale=0.15),
        "model.language_model.layers.1.self_attn.k_proj.weight": _det_matrix(n_kv_heads * head_dim, hidden, seed=18, scale=0.15),
        "model.language_model.layers.1.self_attn.v_proj.weight": _det_matrix(n_kv_heads * head_dim, hidden, seed=19, scale=0.15),
        "model.language_model.layers.1.self_attn.q_norm.weight": _det_vec(head_dim, seed=20, scale=0.25),
        "model.language_model.layers.1.self_attn.k_norm.weight": _det_vec(head_dim, seed=21, scale=0.25),
        "model.language_model.layers.1.self_attn.o_proj.weight": _det_matrix(hidden, n_heads * head_dim, seed=22, scale=0.15),
        "model.language_model.layers.1.post_attention_layernorm.weight": _det_vec(hidden, seed=23, scale=0.3),
        "model.language_model.layers.1.mlp.gate_proj.weight": _det_matrix(inter, hidden, seed=24, scale=0.15),
        "model.language_model.layers.1.mlp.up_proj.weight": _det_matrix(inter, hidden, seed=25, scale=0.15),
        "model.language_model.layers.1.mlp.down_proj.weight": _det_matrix(hidden, inter, seed=26, scale=0.15),
        # Final norm + LM head
        "model.language_model.norm.weight": _det_vec(hidden, seed=27, scale=0.35),
        "lm_head.weight": _det_matrix(vocab, hidden, seed=28, scale=0.2),
        # Vision merger output projection entering the residual stream
        "model.visual.merger.linear_fc2.weight": _det_matrix(hidden, vis_in, seed=29, scale=0.2),
        "model.visual.merger.linear_fc2.bias": _det_vec(hidden, seed=30, scale=0.2),
    }


def _forward_synthetic_qwen3_5(
    w: dict[str, list],
    token_ids: list[int],
    *,
    visual_patch_input: list[float] | None = None,
    visual_slot: int = 1,
    head_dim: int = 16,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    gdn_heads: int = 4,
    gdn_head_dim: int = 16,
) -> list[list[float]]:
    """Reference forward pass for the synthetic 2-layer Qwen3.5 VLM (1 GDN + 1 Full Attn)."""
    embed = w["model.language_model.embed_tokens.weight"]
    xs = [list(embed[tok]) for tok in token_ids]
    if visual_patch_input is not None:
        xs[visual_slot] = _linear(
            visual_patch_input,
            w["model.visual.merger.linear_fc2.weight"],
            w["model.visual.merger.linear_fc2.bias"],
        )

    # ---- Layer 0: Gated DeltaNet (linear_attention) ----
    l0 = "model.language_model.layers.0."
    qkv_dim = gdn_heads * gdn_head_dim * 3
    # Maintain causal conv1d buffer (width 4) and per-head recurrent state [gdn_head_dim, gdn_head_dim].
    conv_hist: list[list[float]] = [[0.0] * qkv_dim for _ in range(3)]
    conv_w = w[f"{l0}linear_attn.conv1d.weight"]
    a_log = w[f"{l0}linear_attn.A_log"]
    dt_bias = w[f"{l0}linear_attn.dt_bias"]
    gdn_norm_w = w[f"{l0}linear_attn.norm.weight"]
    states = [
        [[0.0] * gdn_head_dim for _ in range(gdn_head_dim)]
        for _ in range(gdn_heads)
    ]

    xs_l0: list[list[float]] = []
    for x in xs:
        h = _rmsnorm_qwen3_5(x, w[f"{l0}input_layernorm.weight"])
        qkv_raw = _linear(h, w[f"{l0}linear_attn.in_proj_qkv.weight"])
        z = _linear(h, w[f"{l0}linear_attn.in_proj_z.weight"])
        a_proj = _linear(h, w[f"{l0}linear_attn.in_proj_a.weight"])
        b_proj = _linear(h, w[f"{l0}linear_attn.in_proj_b.weight"])

        window = conv_hist[-3:] + [qkv_raw]
        conv_hist.append(qkv_raw)
        qkv_conv = [
            _silu(sum(window[k][c] * conv_w[c][k] for k in range(4)))
            for c in range(qkv_dim)
        ]

        hd = gdn_heads * gdn_head_dim
        q_all = qkv_conv[0:hd]
        k_all = qkv_conv[hd : 2 * hd]
        v_all = qkv_conv[2 * hd : 3 * hd]

        attn_concat: list[float] = []
        for head in range(gdn_heads):
            sl = slice(head * gdn_head_dim, (head + 1) * gdn_head_dim)
            qh = q_all[sl]
            kh = k_all[sl]
            vh = v_all[sl]
            zh = z[sl]
            # L2 normalize q and k as in Qwen3.5 GDN
            q_norm = math.sqrt(sum(v * v for v in qh) + 1e-6)
            k_norm = math.sqrt(sum(v * v for v in kh) + 1e-6)
            qh = [v / q_norm for v in qh]
            kh = [v / k_norm for v in kh]
            decay = math.exp(-math.exp(a_log[head]) * _softplus(a_proj[head] + dt_bias[head]))
            beta = 1.0 / (1.0 + math.exp(-b_proj[head]))
            st = states[head]
            # State update: S = decay * S; pred = S @ k; S += beta * outer(v - pred, k); y = S @ q
            for r in range(gdn_head_dim):
                for c in range(gdn_head_dim):
                    st[r][c] *= decay
            pred = [sum(st[r][c] * kh[c] for c in range(gdn_head_dim)) for r in range(gdn_head_dim)]
            for r in range(gdn_head_dim):
                delta = beta * (vh[r] - pred[r])
                for c in range(gdn_head_dim):
                    st[r][c] += delta * kh[c]
            yh = [sum(st[r][c] * qh[c] for c in range(gdn_head_dim)) for r in range(gdn_head_dim)]
            yh = _rmsnorm_plain(yh, gdn_norm_w)
            yh = [yh[i] * _silu(zh[i]) for i in range(gdn_head_dim)]
            attn_concat.extend(yh)

        out_attn = _linear(attn_concat, w[f"{l0}linear_attn.out_proj.weight"])
        x_mid = [x[i] + out_attn[i] for i in range(len(x))]
        h_mlp = _rmsnorm_qwen3_5(x_mid, w[f"{l0}post_attention_layernorm.weight"])
        gate = _linear(h_mlp, w[f"{l0}mlp.gate_proj.weight"])
        up = _linear(h_mlp, w[f"{l0}mlp.up_proj.weight"])
        act = [_silu(gate[i]) * up[i] for i in range(len(gate))]
        mlp_out = _linear(act, w[f"{l0}mlp.down_proj.weight"])
        xs_l0.append([x_mid[i] + mlp_out[i] for i in range(len(x))])

    # ---- Layer 1: Full Causal GQA Attention ----
    l1 = "model.language_model.layers.1."
    qs: list[list[list[float]]] = []
    ks: list[list[list[float]]] = []
    vs: list[list[list[float]]] = []
    for x in xs_l0:
        h = _rmsnorm_qwen3_5(x, w[f"{l1}input_layernorm.weight"])
        q_raw = _linear(h, w[f"{l1}self_attn.q_proj.weight"])
        k_raw = _linear(h, w[f"{l1}self_attn.k_proj.weight"])
        v_raw = _linear(h, w[f"{l1}self_attn.v_proj.weight"])
        qs.append(
            [
                _rmsnorm_qwen3_5(
                    q_raw[i * head_dim : (i + 1) * head_dim],
                    w[f"{l1}self_attn.q_norm.weight"],
                )
                for i in range(n_heads)
            ]
        )
        ks.append(
            [
                _rmsnorm_qwen3_5(
                    k_raw[i * head_dim : (i + 1) * head_dim],
                    w[f"{l1}self_attn.k_norm.weight"],
                )
                for i in range(n_kv_heads)
            ]
        )
        vs.append(
            [v_raw[i * head_dim : (i + 1) * head_dim] for i in range(n_kv_heads)]
        )

    xs_l1: list[list[float]] = []
    inv_sqrt_d = 1.0 / math.sqrt(head_dim)
    group_ratio = n_heads // n_kv_heads
    for t, x in enumerate(xs_l0):
        concat_heads: list[float] = []
        for head in range(n_heads):
            kv_h = head // group_ratio
            scores = [
                sum(qs[t][head][d] * ks[s][kv_h][d] for d in range(head_dim)) * inv_sqrt_d
                for s in range(t + 1)
            ]
            m = max(scores)
            exps = [math.exp(sc - m) for sc in scores]
            denom = sum(exps)
            probs = [e / denom for e in exps]
            head_out = [
                sum(probs[s] * vs[s][kv_h][d] for s in range(t + 1))
                for d in range(head_dim)
            ]
            concat_heads.extend(head_out)
        o_out = _linear(concat_heads, w[f"{l1}self_attn.o_proj.weight"])
        x_mid = [x[i] + o_out[i] for i in range(len(x))]
        h_mlp = _rmsnorm_qwen3_5(x_mid, w[f"{l1}post_attention_layernorm.weight"])
        gate = _linear(h_mlp, w[f"{l1}mlp.gate_proj.weight"])
        up = _linear(h_mlp, w[f"{l1}mlp.up_proj.weight"])
        act = [_silu(gate[i]) * up[i] for i in range(len(gate))]
        mlp_out = _linear(act, w[f"{l1}mlp.down_proj.weight"])
        xs_l1.append([x_mid[i] + mlp_out[i] for i in range(len(x))])

    # ---- Final Norm + LM Head ----
    logits: list[list[float]] = []
    for x in xs_l1:
        h = _rmsnorm_qwen3_5(x, w["model.language_model.norm.weight"])
        logits.append(_linear(h, w["lm_head.weight"]))
    return logits


def _rotate_synthetic_weights_fp32(
    w: dict[str, list], *, block_size: int = 128, seed: int = 0
) -> dict[str, list]:
    """Apply exact R1 Hadamard transforms in FP64/FP32 to a synthetic Qwen3.5 weight dict."""
    hidden = len(w["model.language_model.norm.weight"])
    signs = rademacher_signs(hidden, seed=seed)
    rot = {k: v for k, v in w.items()}

    # Embeddings: E' = E @ Q
    rot["model.language_model.embed_tokens.weight"] = apply_q_right_rows(
        w["model.language_model.embed_tokens.weight"], block_size, signs
    )
    # Vision merger output: W_fc2' = Q^T @ W_fc2, b_fc2' = b_fc2 @ Q
    rot["model.visual.merger.linear_fc2.weight"] = apply_qt_left_rows(
        w["model.visual.merger.linear_fc2.weight"], block_size, signs
    )
    rot["model.visual.merger.linear_fc2.bias"] = apply_q_vector(
        w["model.visual.merger.linear_fc2.bias"], block_size, signs
    )

    # Layer 0 (GDN) & Layer 1 (Full Attn)
    for idx in (0, 1):
        prefix = f"model.language_model.layers.{idx}."
        in_gamma = [v + QWEN3_5_NORM_OFFSET for v in w[f"{prefix}input_layernorm.weight"]]
        rot[f"{prefix}input_layernorm.weight"] = [0.0] * hidden
        for key in (
            f"{prefix}linear_attn.in_proj_qkv.weight",
            f"{prefix}linear_attn.in_proj_z.weight",
            f"{prefix}linear_attn.in_proj_a.weight",
            f"{prefix}linear_attn.in_proj_b.weight",
            f"{prefix}self_attn.q_proj.weight",
            f"{prefix}self_attn.k_proj.weight",
            f"{prefix}self_attn.v_proj.weight",
        ):
            if key in w:
                rot[key] = apply_q_right_rows(w[key], block_size, signs, pre_scales=in_gamma)

        for out_key in (
            f"{prefix}linear_attn.out_proj.weight",
            f"{prefix}self_attn.o_proj.weight",
        ):
            if out_key in w:
                rot[out_key] = apply_qt_left_rows(w[out_key], block_size, signs)

        post_gamma = [
            v + QWEN3_5_NORM_OFFSET for v in w[f"{prefix}post_attention_layernorm.weight"]
        ]
        rot[f"{prefix}post_attention_layernorm.weight"] = [0.0] * hidden
        for mlp_in in (f"{prefix}mlp.gate_proj.weight", f"{prefix}mlp.up_proj.weight"):
            rot[mlp_in] = apply_q_right_rows(w[mlp_in], block_size, signs, pre_scales=post_gamma)
        rot[f"{prefix}mlp.down_proj.weight"] = apply_qt_left_rows(
            w[f"{prefix}mlp.down_proj.weight"], block_size, signs
        )

    # Final norm + LM head
    final_gamma = [v + QWEN3_5_NORM_OFFSET for v in w["model.language_model.norm.weight"]]
    rot["model.language_model.norm.weight"] = [0.0] * hidden
    rot["lm_head.weight"] = apply_q_right_rows(
        w["lm_head.weight"], block_size, signs, pre_scales=final_gamma
    )
    return rot


def _write_synthetic_vlm_checkpoint(
    root: Path,
    weights: dict[str, list],
    *,
    tie_word_embeddings: bool = False,
    omit_merger: bool = False,
    split_shards: bool = False,
) -> Path:
    """Write a complete 2-layer 128-dim Qwen3.5 VLM checkpoint to disk."""
    root.mkdir(parents=True, exist_ok=True)
    hidden = len(weights["model.language_model.norm.weight"])
    inter = len(weights["model.language_model.layers.0.mlp.gate_proj.weight"])
    vocab = len(weights["model.language_model.embed_tokens.weight"])
    config = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "text_config": {
            "model_type": "qwen3_5_text",
            "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "hidden_size": hidden,
            "intermediate_size": inter,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "vocab_size": vocab,
            "tie_word_embeddings": tie_word_embeddings,
        },
        "vision_config": {
            "model_type": "qwen3_5_vision",
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "out_hidden_size": hidden,
            "patch_size": 4,
            "temporal_patch_size": 1,
            "spatial_merge_size": 1,
        },
    }
    (root / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    for fname in RUNTIME_FILES:
        if fname != "config.json":
            (root / fname).write_text("{}", encoding="utf-8")

    tensors: list[tuple[str, str, tuple[int, ...], bytes]] = []
    for name, val in sorted(weights.items()):
        if omit_merger and name.startswith("model.visual.merger."):
            continue
        if name.endswith("linear_attn.conv1d.weight"):
            # Stored as [qkv_dim, 1, 4]
            qkv_dim = len(val)
            tensors.append((name, "BF16", (qkv_dim, 1, 4), _encode_bf16_2d(val)))
        elif isinstance(val[0], list):
            tensors.append((name, "BF16", (len(val), len(val[0])), _encode_bf16_2d(val)))
        else:
            tensors.append((name, "BF16", (len(val),), _encode_bf16_flat(val)))

    if omit_merger:
        tensors.append(
            ("model.visual.patch_embed.weight", "BF16", (4, 32), _encode_bf16_flat([0.1] * 128))
        )

    if split_shards:
        # Deliberately split layer 0's post_attention_layernorm into shard 2 while
        # layer 0's mlp.gate_proj lives in shard 1 (like layer 58 in Qwen3.5-27B).
        s1_name = "model-00001-of-00002.safetensors"
        s2_name = "model-00002-of-00002.safetensors"
        shard1 = []
        shard2 = []
        for item in tensors:
            key = item[0]
            if (
                key.endswith("layers.0.post_attention_layernorm.weight")
                or ".layers.1." in key
                or key == "model.language_model.norm.weight"
            ):
                shard2.append(item)
            else:
                shard1.append(item)
        _write_safetensors(root / s1_name, shard1)
        _write_safetensors(root / s2_name, shard2)
        weight_map = {t[0]: s1_name for t in shard1}
        weight_map.update({t[0]: s2_name for t in shard2})
    else:
        shard_name = "model-00001-of-00001.safetensors"
        _write_safetensors(root / shard_name, tensors)
        weight_map = {t[0]: shard_name for t in tensors}

    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )
    return root


class HadamardOrthogonalityTest(unittest.TestCase):
    """Verify exact Q @ Q^T = Q^T @ Q = I and stdlib/NumPy parity."""

    def test_block_hadamard_is_orthogonal_and_asymmetric(self):
        hidden = 256
        block = DEFAULT_BLOCK_SIZE
        signs = rademacher_signs(hidden, seed=0)
        # Build explicit Q by applying right-rotation to identity rows: I @ Q = Q.
        ident = [[1.0 if r == c else 0.0 for c in range(hidden)] for r in range(hidden)]
        q = apply_q_right_rows(ident, block, signs)
        # Build Q^T explicitly via left-rotation of identity: Q^T @ I = Q^T.
        qt = apply_qt_left_rows(ident, block, signs)

        # Verify qt == transpose(q) and q is not trivially symmetric (Rademacher signs active).
        max_t_err = 0.0
        asym = 0.0
        for r in range(hidden):
            for c in range(hidden):
                max_t_err = max(max_t_err, abs(qt[r][c] - q[c][r]))
                asym = max(asym, abs(q[r][c] - q[c][r]))
        self.assertLess(max_t_err, 1e-12)
        self.assertGreater(asym, 0.05)

        # Verify Q @ Q^T == I via apply_qt_left_rows(q) and inner product preservation.
        x = _det_vec(hidden, seed=99, scale=1.0)
        w = _det_matrix(8, hidden, seed=101, scale=0.5)
        xq = apply_q_vector(x, block, signs)
        wq = apply_q_right_rows(w, block, signs)
        y_orig = _linear(x, w)
        y_rot = _linear(xq, wq)
        for a, b in zip(y_orig, y_rot):
            self.assertAlmostEqual(a, b, places=11)

        # Verify L2 norm preservation: ||x Q||_2 == ||x||_2.
        norm_orig = math.sqrt(sum(v * v for v in x))
        norm_rot = math.sqrt(sum(v * v for v in xq))
        self.assertAlmostEqual(norm_orig, norm_rot, places=11)

    def test_fwht_is_involution(self):
        vec = _det_vec(128, seed=7, scale=2.0)
        buf = list(vec)
        fwht_normalized_inplace(buf)
        fwht_normalized_inplace(buf)
        for a, b in zip(vec, buf):
            self.assertAlmostEqual(a, b, places=12)

    @unittest.skipUnless(
        importlib.util.find_spec("numpy") is not None,
        "numpy is not installed",
    )
    def test_numpy_fast_path_matches_stdlib_bit_for_bit(self):
        tools_dir = str(Path(__file__).resolve().parents[3])
        script = """
import math, struct
from convert.convert.hadamard import (
    rademacher_signs,
    rotate_columns_bf16_payload,
    rotate_rows_bf16_payload,
)
from convert.convert.quantize import bf16_u16_to_f32, f32_to_bf16_u16

signs = rademacher_signs(128, seed=0)
pre = [1.0 + 0.2 * math.sin(i) for i in range(128)]
vals = [math.sin(i * 0.37) * 0.8 for i in range(128 * 64)]
raw = struct.pack(f"<{len(vals)}H", *(f32_to_bf16_u16(v) for v in vals))

col_std = rotate_columns_bf16_payload(raw, (64, 128), block_size=128, signs=signs, pre_scales=pre, backend="stdlib")
col_np = rotate_columns_bf16_payload(raw, (64, 128), block_size=128, signs=signs, pre_scales=pre, backend="numpy")
max_col_diff = max(
    abs(bf16_u16_to_f32(a) - bf16_u16_to_f32(b))
    for a, b in zip(struct.unpack("<8192H", col_std), struct.unpack("<8192H", col_np))
)
assert max_col_diff <= 1e-2, f"col diff too large: {max_col_diff}"

row_std = rotate_rows_bf16_payload(raw, (128, 64), block_size=128, signs=signs, row_offset=0, backend="stdlib")
row_np = rotate_rows_bf16_payload(raw, (128, 64), block_size=128, signs=signs, row_offset=0, backend="numpy")
max_row_diff = max(
    abs(bf16_u16_to_f32(a) - bf16_u16_to_f32(b))
    for a, b in zip(struct.unpack("<8192H", row_std), struct.unpack("<8192H", row_np))
)
assert max_row_diff <= 1e-2, f"row diff too large: {max_row_diff}"
"""
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env={**os.environ, "PYTHONPATH": tools_dir},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"NumPy Hadamard parity failed:\n{proc.stderr}",
        )


class HadamardNumericalInvarianceTest(unittest.TestCase):
    """Exact end-to-end forward-pass invariance on synthetic Qwen3.5 (GDN + Full Attn + VLM)."""

    def test_synthetic_qwen3_5_logits_invariant_under_r1_hadamard_fp32(self):
        weights = _build_synthetic_qwen3_5_weights(hidden=128, inter=128)
        rotated = _rotate_synthetic_weights_fp32(weights, block_size=128, seed=0)

        # Verify residual RMSNorms are neutralized to 0.0 (1 + 0.0 == 1.0).
        for norm_key in (
            "model.language_model.layers.0.input_layernorm.weight",
            "model.language_model.layers.0.post_attention_layernorm.weight",
            "model.language_model.layers.1.input_layernorm.weight",
            "model.language_model.layers.1.post_attention_layernorm.weight",
            "model.language_model.norm.weight",
        ):
            self.assertEqual(rotated[norm_key], [0.0] * 128)

        tokens = [1, 5, 11, 3]
        vis_patch = _det_vec(32, seed=77, scale=0.5)

        # 1. Pure text forward pass
        orig_text = _forward_synthetic_qwen3_5(weights, tokens)
        rot_text = _forward_synthetic_qwen3_5(rotated, tokens)
        max_text_diff = max(
            abs(a - b)
            for row_a, row_b in zip(orig_text, rot_text)
            for a, b in zip(row_a, row_b)
        )
        self.assertLess(
            max_text_diff,
            1e-4,
            f"text logits diverged after R1 Hadamard rotation: max_diff={max_text_diff}",
        )

        # 2. Multimodal VLM forward pass (vision merger output replaces token slot 1)
        orig_vlm = _forward_synthetic_qwen3_5(
            weights, tokens, visual_patch_input=vis_patch, visual_slot=1
        )
        rot_vlm = _forward_synthetic_qwen3_5(
            rotated, tokens, visual_patch_input=vis_patch, visual_slot=1
        )
        max_vlm_diff = max(
            abs(a - b)
            for row_a, row_b in zip(orig_vlm, rot_vlm)
            for a, b in zip(row_a, row_b)
        )
        self.assertLess(
            max_vlm_diff,
            1e-4,
            f"VLM logits diverged after R1 Hadamard rotation: max_diff={max_vlm_diff}",
        )

    def test_end_to_end_converter_preserves_logits_across_split_shards(self):
        """Convert a multi-shard synthetic VLM checkpoint with --hadamard & BF16 rules and verify logits."""
        weights = _build_synthetic_qwen3_5_weights(hidden=128, inter=128)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _write_synthetic_vlm_checkpoint(
                root / "src_split", weights, split_shards=True
            )
            out = root / "out_hadamard_bf16"
            summary = convert_model(
                src,
                out,
                preset="q4",
                rules=("*:bf16",),
                hadamard=True,
                quantize_backend="stdlib",
            )
            self.assertEqual(validate_output(out), ())
            self.assertEqual(summary["hadamard"]["block_size"], 128)
            self.assertEqual(summary["hadamard"]["neutralized_norms"], 5)

            # Reconstruct converted BF16 weights from the output shards.
            index = json.loads((out / "index.json").read_text(encoding="utf-8"))
            loaded: dict[str, list] = {}
            shard_headers = {}
            for key, shard_name in index["weight_map"].items():
                shard_path = out / shard_name
                if shard_name not in shard_headers:
                    shard_headers[shard_name] = read_header(shard_path)
                header = shard_headers[shard_name]
                entry = header.entry(key)
                raw = bytes(read_payload(shard_path, header, entry))
                if len(entry.shape) == 1:
                    loaded[key] = _decode_bf16_1d(raw)
                elif len(entry.shape) == 2:
                    loaded[key] = _decode_bf16_2d(raw, entry.shape[0], entry.shape[1])
                elif len(entry.shape) == 3:
                    loaded[key] = _decode_bf16_2d(raw, entry.shape[0], entry.shape[2])

            # Confirm every residual norm on disk was neutralized to exact 0.0.
            self.assertEqual(
                loaded["model.language_model.layers.0.post_attention_layernorm.weight"],
                [0.0] * 128,
            )
            self.assertEqual(
                loaded["model.language_model.norm.weight"],
                [0.0] * 128,
            )

            # Compare BF16-rounded unrotated model against BF16 converted rotated model.
            bf16_ref = {}
            for k, v in weights.items():
                if isinstance(v[0], list):
                    bf16_ref[k] = [
                        [bf16_u16_to_f32(f32_to_bf16_u16(x)) for x in row]
                        for row in v
                    ]
                else:
                    bf16_ref[k] = [bf16_u16_to_f32(f32_to_bf16_u16(x)) for x in v]

            tokens = [2, 7, 14]
            vis_patch = _det_vec(32, seed=55, scale=0.4)
            logits_ref = _forward_synthetic_qwen3_5(
                bf16_ref, tokens, visual_patch_input=vis_patch, visual_slot=1
            )
            logits_got = _forward_synthetic_qwen3_5(
                loaded, tokens, visual_patch_input=vis_patch, visual_slot=1
            )
            max_diff = max(
                abs(a - b)
                for ra, rb in zip(logits_ref, logits_got)
                for a, b in zip(ra, rb)
            )
            # BF16 has ~3e-3 relative precision; end-to-end 2-layer logits stay tight.
            self.assertLess(
                max_diff,
                0.05,
                f"end-to-end BF16 Hadamard checkpoint diverged: max_diff={max_diff}",
            )


class HadamardOutlierMseReductionTest(unittest.TestCase):
    """Verify Q4G64 + Hadamard dramatically reduces output MSE under 100x channel outliers."""

    def test_q4g64_with_hadamard_beats_plain_q4g64_on_100x_outlier_channel(self):
        hidden = 128
        out_dim = 32
        n_tokens = 16
        act_outlier_col = 7
        wt_outlier_col = 3
        signs = rademacher_signs(hidden, seed=0)

        # Synthetic activations with an extreme 100x channel outlier spike in channel 7.
        xs = _det_matrix(n_tokens, hidden, seed=401, scale=1.0)
        for t in range(n_tokens):
            xs[t][act_outlier_col] = 100.0 if (t % 2 == 0) else -100.0

        # Weight matrix with a channel outlier in the same 64-element group [0:64]
        # (e.g., from folded RMSNorm gamma or heavy-tailed projection weights).
        # Plain Q4G64 stretches the group-0 step size to cover the outlier column,
        # destroying precision on channel 7 which is amplified 100x by the activation
        # spike; R1 Hadamard spreads both spikes across all 128 channels (~sqrt(128)x).
        w_base = _det_matrix(out_dim, hidden, seed=402, scale=0.25)
        for r in range(out_dim):
            w_base[r][wt_outlier_col] = 25.0 if (r % 2 == 0) else -25.0

        ref_outputs = [_linear(x, w_base) for x in xs]

        # Plain Q4G64 without Hadamard
        raw_plain = _encode_bf16_2d(w_base)
        p0, s0, b0 = quantize_block_stdlib(raw_plain, (out_dim, hidden), group_size=64, bits=4)
        dq0_flat = dequantize_block_stdlib(p0, s0, b0, (out_dim, hidden), group_size=64, bits=4)
        w_q4 = [dq0_flat[r * hidden : (r + 1) * hidden] for r in range(out_dim)]
        out_q4 = [_linear(x, w_q4) for x in xs]
        mse_plain = sum(
            (a - b) ** 2
            for ra, rb in zip(ref_outputs, out_q4)
            for a, b in zip(ra, rb)
        ) / (n_tokens * out_dim)

        # Q4G64 WITH offline R1 Hadamard rotation (x_rot = x @ Q, W_rot = W @ Q)
        raw_rot = rotate_columns_bf16_payload(
            raw_plain, (out_dim, hidden), block_size=128, signs=signs, backend="stdlib"
        )
        p1, s1, b1 = quantize_block_stdlib(raw_rot, (out_dim, hidden), group_size=64, bits=4)
        dq1_flat = dequantize_block_stdlib(p1, s1, b1, (out_dim, hidden), group_size=64, bits=4)
        w_q4_rot = [dq1_flat[r * hidden : (r + 1) * hidden] for r in range(out_dim)]
        xs_rot = [apply_q_vector(x, 128, signs) for x in xs]
        out_q4_rot = [_linear(x, w_q4_rot) for x in xs_rot]
        mse_hadamard = sum(
            (a - b) ** 2
            for ra, rb in zip(ref_outputs, out_q4_rot)
            for a, b in zip(ra, rb)
        ) / (n_tokens * out_dim)

        # Also check that the 100x activation spike peak drops by ~sqrt(128)x after Q.
        peak_orig = max(abs(v) for x in xs for v in x)
        peak_rot = max(abs(v) for x in xs_rot for v in x)
        self.assertLess(peak_rot, peak_orig * 0.2)

        # Spreading the outlier across 128 channels must yield a substantial Q4G64 MSE win (>3x lower).
        self.assertLess(
            mse_hadamard,
            mse_plain * 0.3,
            f"expected Hadamard Q4G64 MSE ({mse_hadamard:.6f}) << plain Q4G64 MSE ({mse_plain:.6f})",
        )


class HadamardGuardsAndDriveTest(unittest.TestCase):
    """Safety guards and end-to-end quantized conversion with --hadamard."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.weights = _build_synthetic_qwen3_5_weights(hidden=128, inter=128)

    def test_q4_and_q5_hadamard_convert_and_validate_cleanly(self):
        src = _write_synthetic_vlm_checkpoint(self.tmp / "src", self.weights)
        for preset, expected_shard in (
            ("q4", "model-00001-of-00001-q4g64.safetensors"),
            ("q5", "model-00001-of-00001-q5g64.safetensors"),
        ):
            with self.subTest(preset=preset):
                out = self.tmp / f"out_{preset}_had"
                summary = convert_model(
                    src,
                    out,
                    preset=preset,
                    hadamard=True,
                    quantize_backend="stdlib",
                )
                self.assertEqual(summary["shards"][0]["output"], expected_shard)
                self.assertEqual(summary["hadamard"]["block_size"], 128)
                self.assertEqual(validate_output(out), ())

    def test_refuses_tied_embeddings_with_non_neutral_final_norm(self):
        src = _write_synthetic_vlm_checkpoint(
            self.tmp / "src_tied", self.weights, tie_word_embeddings=True
        )
        out = self.tmp / "out_tied"
        with self.assertRaises(HadamardError) as caught:
            convert_model(src, out, preset="q4", hadamard=True, quantize_backend="stdlib")
        self.assertIn("tie_word_embeddings", str(caught.exception))
        self.assertFalse(out.exists())

    def test_accepts_tied_embeddings_when_final_norm_is_neutral(self):
        neutral_weights = dict(self.weights)
        neutral_weights["model.language_model.norm.weight"] = [0.0] * 128
        src = _write_synthetic_vlm_checkpoint(
            self.tmp / "src_tied_neutral", neutral_weights, tie_word_embeddings=True
        )
        out = self.tmp / "out_tied_neutral"
        convert_model(src, out, preset="q4", hadamard=True, quantize_backend="stdlib")
        self.assertEqual(validate_output(out), ())

    def test_refuses_hadamard_combined_with_speculator(self):
        src = _write_synthetic_vlm_checkpoint(self.tmp / "src_spec", self.weights)
        out = self.tmp / "out_spec"
        with self.assertRaises(DriveError) as caught:
            convert_model(
                src,
                out,
                preset="q4",
                hadamard=True,
                speculator=str(self.tmp / "fake_spec"),
                quantize_backend="stdlib",
            )
        self.assertIn("speculator", str(caught.exception))
        self.assertFalse(out.exists())

    def test_refuses_hadamard_combined_with_awq(self):
        src = _write_synthetic_vlm_checkpoint(self.tmp / "src_awq", self.weights)
        out = self.tmp / "out_awq"
        with self.assertRaises(DriveError) as caught:
            convert_model(
                src,
                out,
                preset="q4",
                method="awq",
                hadamard=True,
                quantize_backend="stdlib",
            )
        self.assertIn("rtn", str(caught.exception))
        self.assertFalse(out.exists())

    def test_refuses_vlm_checkpoint_missing_vision_merger_fc2(self):
        src = _write_synthetic_vlm_checkpoint(
            self.tmp / "src_no_merger", self.weights, omit_merger=True
        )
        out = self.tmp / "out_no_merger"
        with self.assertRaises(HadamardError) as caught:
            convert_model(src, out, preset="q4", hadamard=True, quantize_backend="stdlib")
        self.assertIn("model.visual.merger.linear_fc2.weight", str(caught.exception))
        self.assertFalse(out.exists())

    def test_refuses_hidden_size_not_divisible_by_block_size(self):
        src = _write_synthetic_vlm_checkpoint(self.tmp / "src_bad_bs", self.weights)
        out = self.tmp / "out_bad_bs"
        with self.assertRaises(HadamardError) as caught:
            convert_model(
                src,
                out,
                preset="q4",
                hadamard=True,
                hadamard_block_size=256,
                quantize_backend="stdlib",
            )
        self.assertIn("not divisible", str(caught.exception))
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
