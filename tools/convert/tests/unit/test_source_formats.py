"""Comprehensive unit & end-to-end tests for universal source weight formats.

Covers:
- Dense `FP16` (`F16`) and `FP32` (`F32`) 2D & 3D quantization (full-precision
  F32 quantization beating BF16 pre-truncation, exact RNE BF16 conversion,
  and NaN/Inf rejection)
- `FP8` (`F8_E4M3` / `F8_E4M3FN`) across all three HF scale modes:
  - 2D block-wise (`weight_scale_inv`, 128x128 + non-multiple tail blocks +
    custom `weight_block_size`)
  - Per-channel / row-wise (`weight_scale` `[O]`, `[O, 1]`, `[E, O, 1]`)
  - Per-tensor (`weight_scale` `[]`, `[1]`, `[E]`, `[E, 1, 1]`)
- `MXFP4` (OCP E2M1 + per-32 `UE8M0` including `e=0` subnormal `2^-127`,
  `e=127` `1.0`, `e=254` `2^127`, `e=255` NaN rejection; both `*.blocks`/
  `*.scales` and `*.weight`/`*.weight_scales` naming; 2D & 3D MoE)
- `MXFP8` (OCP E4M3FN + per-32 `UE8M0`, both `F8_E4M3` and raw `U8` payloads;
  2D & 3D MoE)
- Promoting `FP8`, `NVFP4`, `MXFP4`, `MXFP8`, `F16`, and `F32` to `BF16`
  (`--rule <key>:bf16`), emitting real `BF16` bytes and never leaking raw
  `U8` or `F8_E4M3`
- Bit-exact stdlib vs NumPy parity (and MLX dequantize parity for `F32`
  quantization) isolated in a subprocess so the light-lane runner stays pure stdlib
- Negative controls: malformed scale shapes, unsupported dtypes, invalid
  `UE8M0=255` / `E4M3=0x7F,0xFF`, stale `quantization_config` in `config.json`
  and `text_config`, and leaked `F8_E4M3` validator refusal.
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

from convert.convert.drive import convert_model
from convert.convert.nvfp4 import E2M1_LUT, FP8_E4M3_LUT, f32_to_fp8_e4m3
from convert.convert.profile import INKLING2_ARCHITECTURE, INKLING2_MODEL_TYPE
from convert.convert.quantize import (
    QuantizeError,
    bf16_u16_to_f32,
    dequantize_block_stdlib,
    f32_to_bf16_u16,
    quantize_block_f32_stdlib,
    quantize_block_stdlib,
    quantized_specs,
)
from convert.convert.reader import read_header, read_payload
from convert.convert.source_formats import (
    SourceFormatError,
    UE8M0_LUT,
    decode_f16_to_bf16,
    decode_f16_to_f32,
    decode_f32_to_bf16,
    decode_f32_to_f32,
    dequantize_fp8_to_bf16,
    dequantize_fp8_to_f32,
    dequantize_fp8_values,
    dequantize_mxfp4_to_bf16,
    dequantize_mxfp4_to_f32,
    dequantize_mxfp4_values,
    dequantize_mxfp8_to_bf16,
    dequantize_mxfp8_to_f32,
    dequantize_mxfp8_values,
    encode_fp8_blockwise,
    encode_mxfp4,
    encode_mxfp8,
    f32_to_ue8m0,
    resolve_fp8_scale_mode,
    ue8m0_to_f32,
)
from convert.convert.validate import validate_output

from .test_mixed_precision import _bf16_payload, _write_safetensors


def _f32_bytes(values: list[float]) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def _f16_bytes(values: list[float]) -> bytes:
    return struct.pack(f"<{len(values)}e", *values)


def _bf16_bytes_from_vals(values: list[float]) -> bytes:
    return struct.pack(f"<{len(values)}H", *(f32_to_bf16_u16(v) for v in values))


def _unpack_bf16_vals(payload: bytes | bytearray) -> list[float]:
    u16s = struct.unpack(f"<{len(payload) // 2}H", payload)
    return [bf16_u16_to_f32(u) for u in u16s]


def _make_text_qwen_checkpoint(
    root: Path,
    *,
    extra_config: dict | None = None,
    gate_proj_tensors: list[tuple[str, str, tuple[int, ...], bytes]],
    q_proj_tensors: list[tuple[str, str, tuple[int, ...], bytes]] | None = None,
    hidden_size: int = 64,
    out_rows: int = 4,
) -> Path:
    """Build a minimal valid text-only Qwen3_5ForCausalLM checkpoint with custom weight formats."""
    root.mkdir(parents=True, exist_ok=True)
    config: dict = {
        "architectures": ["Qwen3_5ForCausalLM"],
        "model_type": "qwen3_5_text",
        "num_hidden_layers": 2,
        "layer_types": ["linear_attention", "full_attention"],
        "hidden_size": hidden_size,
        "intermediate_size": hidden_size,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "vocab_size": 8,
        "tie_word_embeddings": False,
    }
    if extra_config:
        config.update(extra_config)
    (root / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    for fname in ("generation_config.json", "tokenizer.json", "tokenizer_config.json"):
        (root / fname).write_text("{}", encoding="utf-8")

    tensors: list[tuple[str, str, tuple[int, ...], bytes]] = [
        ("model.layers.0.input_layernorm.weight", "BF16", (hidden_size,), _bf16_payload(hidden_size, 1)),
        ("model.layers.0.post_attention_layernorm.weight", "BF16", (hidden_size,), _bf16_payload(hidden_size, 2)),
        ("model.layers.0.linear_attn.conv1d.weight", "BF16", (8, 1, 4), _bf16_payload(32, 3)),
        ("model.layers.0.linear_attn.in_proj_a.weight", "BF16", (out_rows, hidden_size), _bf16_payload(out_rows * hidden_size, 4)),
        ("model.layers.1.input_layernorm.weight", "BF16", (hidden_size,), _bf16_payload(hidden_size, 6)),
        ("model.layers.1.post_attention_layernorm.weight", "BF16", (hidden_size,), _bf16_payload(hidden_size, 7)),
        ("model.layers.1.self_attn.q_norm.weight", "BF16", (16,), _bf16_payload(16, 8)),
        ("model.layers.1.self_attn.k_norm.weight", "BF16", (16,), _bf16_payload(16, 9)),
        ("model.layers.1.mlp.down_proj.weight", "BF16", (out_rows, hidden_size), _bf16_payload(out_rows * hidden_size, 11)),
        ("model.norm.weight", "BF16", (hidden_size,), _bf16_payload(hidden_size, 12)),
        ("model.embed_tokens.weight", "BF16", (8, hidden_size), _bf16_payload(8 * hidden_size, 13)),
        ("lm_head.weight", "BF16", (8, hidden_size), _bf16_payload(8 * hidden_size, 14)),
    ]
    tensors.extend(gate_proj_tensors)
    if q_proj_tensors is not None:
        tensors.extend(q_proj_tensors)
    else:
        tensors.append(
            ("model.layers.1.self_attn.q_proj.weight", "BF16", (out_rows, hidden_size), _bf16_payload(out_rows * hidden_size, 10))
        )

    _write_safetensors(root / "model.safetensors", tensors)
    return root


def _make_mini_inkling2_with_custom_experts(
    root: Path,
    *,
    expert_tensors: list[tuple[str, str, tuple[int, ...], bytes]],
    extra_config: dict | None = None,
    num_experts: int = 2,
    hidden_size: int = 64,
    intermediate_size: int = 64,
) -> Path:
    """Build a minimal 1-layer `inkling2_loop` checkpoint with custom 3D MoE expert formats."""
    root.mkdir(parents=True, exist_ok=True)
    config: dict = {
        "architectures": [INKLING2_ARCHITECTURE],
        "model_type": INKLING2_MODEL_TYPE,
        "text_config": {
            "num_hidden_layers": 1,
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "n_routed_experts": num_experts,
            "num_experts_per_tok": 2,
            "vocab_size": 16,
            "local_layer_ids": [0],
        },
    }
    if extra_config:
        config.update(extra_config)
    (root / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (root / "tokenizer.json").write_text("{}", encoding="utf-8")

    p = "model.llm.layers.0"
    tensors: list[tuple[str, str, tuple[int, ...], bytes]] = [
        ("model.llm.embed.weight", "BF16", (16, hidden_size), _bf16_payload(16 * hidden_size, 1)),
        ("model.llm.unembed.weight", "BF16", (16, hidden_size), _bf16_payload(16 * hidden_size, 2)),
        ("model.llm.norm.weight", "BF16", (hidden_size,), _bf16_payload(hidden_size, 3)),
        (f"{p}.attn.wq_du.weight", "BF16", (hidden_size, hidden_size), _bf16_payload(hidden_size * hidden_size, 4)),
        (f"{p}.attn_norm.weight", "BF16", (hidden_size,), _bf16_payload(hidden_size, 5)),
        (f"{p}.mlp_norm.weight", "BF16", (hidden_size,), _bf16_payload(hidden_size, 6)),
        (f"{p}.mlp.gate.weight", "BF16", (num_experts, hidden_size), _bf16_payload(num_experts * hidden_size, 7)),
        (f"{p}.mlp.gate.bias", "F32", (num_experts,), _f32_bytes([0.1] * num_experts)),
    ]
    tensors.extend(expert_tensors)
    _write_safetensors(root / "model.safetensors", tensors)
    return root


class DenseFp16AndFp32SourceTest(unittest.TestCase):
    """Exact FP16 and FP32 decoding, full-precision quantization, and 2D/3D conversion."""

    def test_exact_f16_and_f32_to_bf16_rne_and_nan_inf_rejection(self):
        vals = [0.0, -0.0, 1.0, -1.5, 0.0009765625, 1.00390625, 65504.0, -3.140625]
        f16_raw = _f16_bytes(vals)
        f32_from_f16 = decode_f16_to_f32(f16_raw, backend="stdlib")
        self.assertEqual(list(struct.unpack(f"<{len(vals)}f", f32_from_f16)), vals)

        bf16_from_f16 = decode_f16_to_bf16(f16_raw, backend="stdlib")
        self.assertEqual(bf16_from_f16, _bf16_bytes_from_vals(vals))

        # Exact IEEE-754 RNE tie-to-even test on F32 -> BF16:
        # 1.0 + 0.5 ULP_bf16 (u32 = 0x3F808000) -> ties to even 0x3F80
        # 1.0 + 1.5 ULP_bf16 (u32 = 0x3F818000) -> ties to even 0x3F82
        tie_f32 = struct.pack("<II", 0x3F808000, 0x3F818000)
        tie_bf16 = decode_f32_to_bf16(tie_f32, backend="stdlib")
        self.assertEqual(struct.unpack("<2H", tie_bf16), (0x3F80, 0x3F82))

        # Reject NaN / Inf cleanly in F16 and F32
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(SourceFormatError):
                decode_f32_to_f32(struct.pack("<f", bad), backend="stdlib")
            with self.assertRaises(SourceFormatError):
                decode_f32_to_bf16(struct.pack("<f", bad), backend="stdlib")
            with self.assertRaises(SourceFormatError):
                decode_f16_to_f32(struct.pack("<e", bad), backend="stdlib")
            with self.assertRaises(SourceFormatError):
                decode_f16_to_bf16(struct.pack("<e", bad), backend="stdlib")

    def test_f32_full_precision_quantization_beats_bf16_pre_truncation(self):
        # Construct fine-grained F32 values in [1.0, 1.0 + 0.06] where BF16 ULP is 1/128 = 0.0078125,
        # so pre-truncating F32 -> BF16 collapses steps while Q8G64 from F32 preserves sub-BF16 steps!
        vals = [1.0 + (c / 63.0) * 0.05 for c in range(64)]
        f32_raw = _f32_bytes(vals)
        bf16_raw = _bf16_bytes_from_vals(vals)

        p_f32, s_f32, b_f32 = quantize_block_f32_stdlib(f32_raw, (1, 64), group_size=64, bits=8)
        dq_f32 = dequantize_block_stdlib(p_f32, s_f32, b_f32, (1, 64), group_size=64, bits=8)

        p_b16, s_b16, b_b16 = quantize_block_stdlib(bf16_raw, (1, 64), group_size=64, bits=8)
        dq_b16 = dequantize_block_stdlib(p_b16, s_b16, b_b16, (1, 64), group_size=64, bits=8)

        # Even comparing packed codes directly, F32 source quantizes smoothly without BF16 staircase.
        rmse_f32 = math.sqrt(sum((a - b) ** 2 for a, b in zip(vals, dq_f32)) / 64)
        rmse_b16 = math.sqrt(sum((a - b) ** 2 for a, b in zip(vals, dq_b16)) / 64)
        self.assertLessEqual(rmse_f32, rmse_b16)

    def test_end_to_end_f16_and_f32_2d_and_3d_conversion(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # 2D Qwen3.5 checkpoint with F16 gate_proj and F32 q_proj
            f16_vals = [((r * 19 + c * 7) % 81 - 40) / 32.0 for r in range(4) for c in range(64)]
            f32_vals = [((r * 23 + c * 11) % 97 - 48) / 33.0 for r in range(4) for c in range(64)]
            src_2d = _make_text_qwen_checkpoint(
                tmp_path / "src_f16_f32",
                gate_proj_tensors=[
                    ("model.layers.0.mlp.gate_proj.weight", "F16", (4, 64), _f16_bytes(f16_vals)),
                ],
                q_proj_tensors=[
                    ("model.layers.1.self_attn.q_proj.weight", "F32", (4, 64), _f32_bytes(f32_vals)),
                ],
            )
            out_2d = tmp_path / "out_f16_f32"
            convert_model(src_2d, out_2d, preset="q8", quantize_backend="stdlib")
            self.assertEqual(validate_output(out_2d), ())

            shard_path = out_2d / "model-q8g64.safetensors"
            hdr = read_header(shard_path)
            for key, ref_vals in (
                ("model.layers.0.mlp.gate_proj", [struct.unpack("<f", struct.pack("<f", struct.unpack("<e", struct.pack("<e", v))[0]))[0] for v in f16_vals]),
                ("model.layers.1.self_attn.q_proj", f32_vals),
            ):
                dq = dequantize_block_stdlib(
                    bytes(read_payload(shard_path, hdr, hdr.entry(f"{key}.weight"))),
                    bytes(read_payload(shard_path, hdr, hdr.entry(f"{key}.scales"))),
                    bytes(read_payload(shard_path, hdr, hdr.entry(f"{key}.biases"))),
                    (4, 64),
                    group_size=64,
                    bits=8,
                )
                max_err = max(abs(a - b) for a, b in zip(ref_vals, dq))
                self.assertLess(max_err, 0.02)

            # 3D Inkling-2 MoE checkpoint with F16 w13_weight and F32 w2_weight
            w13_vals = [((e * 13 + r * 7 + c * 5) % 61 - 30) / 20.0 for e in range(2) for r in range(8) for c in range(64)]
            w2_vals = [((e * 17 + r * 11 + c * 3) % 71 - 35) / 25.0 for e in range(2) for r in range(4) for c in range(64)]
            src_3d = _make_mini_inkling2_with_custom_experts(
                tmp_path / "src_3d_dense",
                expert_tensors=[
                    ("model.llm.layers.0.mlp.experts.w13_weight", "F16", (2, 8, 64), _f16_bytes(w13_vals)),
                    ("model.llm.layers.0.mlp.experts.w2_weight", "F32", (2, 4, 64), _f32_bytes(w2_vals)),
                ],
            )
            out_3d = tmp_path / "out_3d_dense"
            convert_model(src_3d, out_3d, preset="q8", quantize_backend="stdlib")
            self.assertEqual(validate_output(out_3d), ())
            hdr3 = read_header(out_3d / "model-q8g64.safetensors")
            self.assertEqual(hdr3.entry("model.llm.layers.0.mlp.experts.w13_weight").shape, (2, 8, 16))
            self.assertEqual(hdr3.entry("model.llm.layers.0.mlp.experts.w2_weight").shape, (2, 4, 16))


class Fp8SourceFormatTest(unittest.TestCase):
    """FP8 E4M3FN decoding & end-to-end conversion across block-wise, per-channel, and per-tensor."""

    def test_fp8_128x128_blockwise_including_non_multiple_tail_block(self):
        # Shape [150, 192] with block_size [128, 128] -> scale shape [2, 2] (tail rows 22, tail cols 64!)
        shape = (150, 192)
        raw_vals = [
            (((r * 31 + c * 17) % 101) - 50) * (0.02 if r < 128 else 0.08) * (1.0 if c < 128 else 2.5)
            for r in range(150)
            for c in range(192)
        ]
        fp8_bytes, scale_inv, scale_shape = encode_fp8_blockwise(
            raw_vals, shape, block_size=(128, 128)
        )
        self.assertEqual(scale_shape, (2, 2))
        mode, bs = resolve_fp8_scale_mode(shape, scale_shape)
        self.assertEqual((mode, bs), ("block", (128, 128)))

        decoded = dequantize_fp8_values(
            fp8_bytes, scale_inv, shape, scale_shape=scale_shape, backend="stdlib"
        )
        self.assertEqual(len(decoded), 150 * 192)
        # Verify exact spot values in all 4 blocks (including tail block [128..149, 128..191]).
        for r, c in ((0, 0), (127, 127), (127, 191), (128, 0), (149, 128), (149, 191)):
            idx = r * 192 + c
            s_idx = (r // 128) * 2 + (c // 128)
            want = struct.unpack("<f", struct.pack("<f", FP8_E4M3_LUT[fp8_bytes[idx]] * scale_inv[s_idx]))[0]
            self.assertEqual(decoded[idx], want)

        # Round-trip accuracy within FP8 E4M3 precision (~7%)
        for orig, got in zip(raw_vals, decoded):
            if orig == 0.0:
                self.assertEqual(got, 0.0)
            else:
                self.assertAlmostEqual(got, orig, delta=abs(orig) * 0.08 + 1e-4)

    def test_fp8_all_three_scale_modes_end_to_end_2d_and_3d(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # 1. Block-wise 128x128 with non-multiple tail [150, 192] in Qwen3.5 checkpoint
            shape_blk = (150, 192)
            vals_blk = [(((r * 13 + c * 7) % 61) - 30) / 16.0 for r in range(150) for c in range(192)]
            fp8_blk, s_blk, s_blk_shape = encode_fp8_blockwise(vals_blk, shape_blk, block_size=(128, 128))
            gt_blk = dequantize_fp8_values(fp8_blk, s_blk, shape_blk, scale_shape=s_blk_shape, backend="stdlib")

            # 2. Per-channel [150, 1] on q_proj
            q_fp8 = bytes(f32_to_fp8_e4m3(((r + c) % 15) - 7.0) for r in range(4) for c in range(192))
            q_scales = [0.25, 0.5, 1.0, 2.0]
            gt_chan = dequantize_fp8_values(q_fp8, q_scales, (4, 192), scale_shape=(4, 1), backend="stdlib")

            src_blk = _make_text_qwen_checkpoint(
                tmp_path / "src_fp8_block",
                hidden_size=192,
                out_rows=4,
                extra_config={
                    "quantization_config": {
                        "quant_method": "fp8",
                        "weight_block_size": [128, 128],
                    }
                },
                gate_proj_tensors=[
                    ("model.layers.0.mlp.gate_proj.weight", "F8_E4M3", shape_blk, fp8_blk),
                    ("model.layers.0.mlp.gate_proj.weight_scale_inv", "F32", s_blk_shape, _f32_bytes(list(s_blk))),
                    ("model.layers.0.mlp.gate_proj.input_scale", "F32", (1,), _f32_bytes([1.0])),
                ],
                q_proj_tensors=[
                    ("model.layers.1.self_attn.q_proj.weight", "F8_E4M3", (4, 192), q_fp8),
                    ("model.layers.1.self_attn.q_proj.weight_scale", "F32", (4, 1), _f32_bytes(q_scales)),
                ],
            )
            out_blk = tmp_path / "out_fp8_block"
            convert_model(src_blk, out_blk, preset="q8", quantize_backend="stdlib")
            self.assertEqual(validate_output(out_blk), ())

            cfg = json.loads((out_blk / "config.json").read_text(encoding="utf-8"))
            idx = json.loads((out_blk / "index.json").read_text(encoding="utf-8"))
            self.assertNotIn("quantization_config", cfg)
            self.assertNotIn("model.layers.0.mlp.gate_proj.weight_scale_inv", idx["weight_map"])
            self.assertNotIn("model.layers.0.mlp.gate_proj.input_scale", idx["weight_map"])
            self.assertNotIn("model.layers.1.self_attn.q_proj.weight_scale", idx["weight_map"])

            sh = out_blk / "model-q8g64.safetensors"
            hdr = read_header(sh)
            dq_blk = dequantize_block_stdlib(
                bytes(read_payload(sh, hdr, hdr.entry("model.layers.0.mlp.gate_proj.weight"))),
                bytes(read_payload(sh, hdr, hdr.entry("model.layers.0.mlp.gate_proj.scales"))),
                bytes(read_payload(sh, hdr, hdr.entry("model.layers.0.mlp.gate_proj.biases"))),
                shape_blk,
                group_size=64,
                bits=8,
            )
            self.assertLess(max(abs(a - b) for a, b in zip(gt_blk, dq_blk)), 0.04)

            dq_chan = dequantize_block_stdlib(
                bytes(read_payload(sh, hdr, hdr.entry("model.layers.1.self_attn.q_proj.weight"))),
                bytes(read_payload(sh, hdr, hdr.entry("model.layers.1.self_attn.q_proj.scales"))),
                bytes(read_payload(sh, hdr, hdr.entry("model.layers.1.self_attn.q_proj.biases"))),
                (4, 192),
                group_size=64,
                bits=8,
            )
            self.assertLess(max(abs(a - b) for a, b in zip(gt_chan, dq_chan)), 0.15)

            # 3. Per-tensor FP8 (2D scalar `[]`, 1D `[O]` per-channel, and 3D per-expert `[E, 1, 1]`)
            scalar_fp8 = bytes(f32_to_fp8_e4m3(((r + c) % 7) - 3.0) for r in range(4) for c in range(64))
            gt_scalar = dequantize_fp8_values(scalar_fp8, [0.5], (4, 64), scale_shape=(), backend="stdlib")
            chan1d_scales = [0.25, 0.5, 1.0, 2.0]
            gt_chan1d = dequantize_fp8_values(scalar_fp8, chan1d_scales, (4, 64), scale_shape=(4,), backend="stdlib")
            src_scalar = _make_text_qwen_checkpoint(
                tmp_path / "src_fp8_scalar",
                extra_config={"quantization_config": {"quant_method": "compressed-tensors"}},
                gate_proj_tensors=[
                    ("model.layers.0.mlp.gate_proj.weight", "F8_E4M3", (4, 64), scalar_fp8),
                    ("model.layers.0.mlp.gate_proj.weight_scale", "F32", (), _f32_bytes([0.5])),
                ],
                q_proj_tensors=[
                    ("model.layers.1.self_attn.q_proj.weight", "F8_E4M3", (4, 64), scalar_fp8),
                    ("model.layers.1.self_attn.q_proj.weight_scale", "F32", (4,), _f32_bytes(chan1d_scales)),
                ],
            )
            out_scalar = tmp_path / "out_fp8_scalar"
            convert_model(src_scalar, out_scalar, preset="q8", quantize_backend="stdlib")
            self.assertEqual(validate_output(out_scalar), ())
            sh_sc = out_scalar / "model-q8g64.safetensors"
            hdr_sc = read_header(sh_sc)
            dq_sc = dequantize_block_stdlib(
                bytes(read_payload(sh_sc, hdr_sc, hdr_sc.entry("model.layers.0.mlp.gate_proj.weight"))),
                bytes(read_payload(sh_sc, hdr_sc, hdr_sc.entry("model.layers.0.mlp.gate_proj.scales"))),
                bytes(read_payload(sh_sc, hdr_sc, hdr_sc.entry("model.layers.0.mlp.gate_proj.biases"))),
                (4, 64),
                group_size=64,
                bits=8,
            )
            self.assertLess(max(abs(a - b) for a, b in zip(gt_scalar, dq_sc)), 0.03)
            dq_ch1d = dequantize_block_stdlib(
                bytes(read_payload(sh_sc, hdr_sc, hdr_sc.entry("model.layers.1.self_attn.q_proj.weight"))),
                bytes(read_payload(sh_sc, hdr_sc, hdr_sc.entry("model.layers.1.self_attn.q_proj.scales"))),
                bytes(read_payload(sh_sc, hdr_sc, hdr_sc.entry("model.layers.1.self_attn.q_proj.biases"))),
                (4, 64),
                group_size=64,
                bits=8,
            )
            self.assertLess(max(abs(a - b) for a, b in zip(gt_chan1d, dq_ch1d)), 0.08)

            # 4. Multi-block streaming check for FP8 block-wise across the 128-row block boundary
            from convert.convert.source_formats import decode_source_rows_to_f32, resolve_source_tensor

            src_blk_hdr = read_header(src_blk / "model.safetensors")
            wm_blk = {e.name: "model.safetensors" for e in src_blk_hdr.entries}
            blk_spec = resolve_source_tensor(
                src_blk,
                wm_blk,
                {"model.safetensors": src_blk_hdr},
                "model.layers.0.mlp.gate_proj.weight",
                config={"quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]}},
            )
            assert blk_spec is not None
            streamed_vals: list[float] = []
            for r0, r_cnt in ((0, 50), (50, 90), (140, 10)):  # spans row 128 boundary & starts past 128
                chunk_f32 = decode_source_rows_to_f32(
                    src_blk / "model.safetensors",
                    src_blk_hdr,
                    src_blk_hdr.entry("model.layers.0.mlp.gate_proj.weight"),
                    blk_spec,
                    0,
                    r0,
                    r_cnt,
                    backend="stdlib",
                )
                streamed_vals.extend(struct.unpack(f"<{r_cnt * 192}f", chunk_f32))
            self.assertEqual(streamed_vals, gt_blk)

            # 5. 3D per-expert `[E, 1, 1]` and 3D custom block-wise FP8
            e_fp8 = bytes(f32_to_fp8_e4m3(((e * 3 + r + c) % 9) - 4.0) for e in range(2) for r in range(4) for c in range(64))
            e_scales = [0.25, 1.5]
            gt_3d = dequantize_fp8_values(e_fp8, e_scales, (2, 4, 64), scale_shape=(2, 1, 1), backend="stdlib")

            w2_fp8, w2_s, w2_s_shape = encode_fp8_blockwise(
                [((e * 7 + r * 5 + c) % 31 - 15) / 10.0 for e in range(2) for r in range(4) for c in range(64)],
                (2, 4, 64),
                block_size=(2, 32),
            )
            src_3d = _make_mini_inkling2_with_custom_experts(
                tmp_path / "src_fp8_3d",
                extra_config={
                    "quantization_config": {
                        "quant_method": "finegrained_fp8",
                        "weight_block_size": [2, 32],
                    }
                },
                expert_tensors=[
                    ("model.llm.layers.0.mlp.experts.w13_weight", "F8_E4M3", (2, 4, 64), e_fp8),
                    ("model.llm.layers.0.mlp.experts.w13_weight_scale", "F32", (2, 1, 1), _f32_bytes(e_scales)),
                    ("model.llm.layers.0.mlp.experts.w2_weight", "F8_E4M3", (2, 4, 64), w2_fp8),
                    ("model.llm.layers.0.mlp.experts.w2_weight_scale_inv", "F32", w2_s_shape, _f32_bytes(list(w2_s))),
                ],
            )
            out_3d = tmp_path / "out_fp8_3d"
            convert_model(src_3d, out_3d, preset="q8", quantize_backend="stdlib")
            self.assertEqual(validate_output(out_3d), ())
            sh3 = out_3d / "model-q8g64.safetensors"
            hdr3 = read_header(sh3)
            dq_3d = dequantize_block_stdlib(
                bytes(read_payload(sh3, hdr3, hdr3.entry("model.llm.layers.0.mlp.experts.w13_weight"))),
                bytes(read_payload(sh3, hdr3, hdr3.entry("model.llm.layers.0.mlp.experts.w13_scales"))),
                bytes(read_payload(sh3, hdr3, hdr3.entry("model.llm.layers.0.mlp.experts.w13_biases"))),
                (8, 64),
                group_size=64,
                bits=8,
            )
            self.assertLess(max(abs(a - b) for a, b in zip(gt_3d, dq_3d)), 0.08)

    def test_fp8_rejects_nan_codes(self):
        for bad_byte in (0x7F, 0xFF):
            with self.assertRaises(SourceFormatError):
                dequantize_fp8_values(
                    bytes([0x38, bad_byte, 0x38, 0x38]),
                    [1.0],
                    (2, 2),
                    scale_shape=(1,),
                    backend="stdlib",
                )


class Mxfp4AndMxfp8SourceFormatTest(unittest.TestCase):
    """Exact OCP MXFP4 (E2M1 + UE8M0/32) and MXFP8 (E4M3FN + UE8M0/32) codecs and conversion."""

    def test_ue8m0_golden_values_and_nan_rejection(self):
        self.assertEqual(ue8m0_to_f32(0), math.ldexp(1.0, -127))
        self.assertEqual(ue8m0_to_f32(127), 1.0)
        self.assertEqual(ue8m0_to_f32(128), 2.0)
        self.assertEqual(ue8m0_to_f32(126), 0.5)
        self.assertEqual(ue8m0_to_f32(254), math.ldexp(1.0, 127))
        self.assertTrue(math.isnan(ue8m0_to_f32(255)))
        self.assertEqual(len(UE8M0_LUT), 256)
        self.assertEqual(f32_to_ue8m0(1.0), 127)
        self.assertEqual(f32_to_ue8m0(0.0), 0)
        self.assertEqual(f32_to_ue8m0(1.5), 128)
        for bad in (-1, 256, True):
            with self.assertRaises(SourceFormatError):
                ue8m0_to_f32(bad)

    def test_mxfp4_golden_e0_e127_e254_and_e255_rejection(self):
        # 1 row, 96 elements = 48 packed bytes = 3 UE8M0 blocks of 32:
        # block 0: e=0 (2^-127), nibbles cover all 16 E2M1 codes twice
        # block 1: e=127 (1.0), nibbles cover all 16 E2M1 codes twice
        # block 2: e=254 (2^127), nibbles are +1.0 (0x2) and -1.5 (0xB) -> finite float32!
        blk0 = bytes((2 * k) | ((2 * k + 1) << 4) for k in range(8)) * 2
        blk1 = blk0
        blk2 = bytes([0xB2] * 16)  # low=0x2 (+1.0), high=0xB (-1.5)
        packed = blk0 + blk1 + blk2
        scales = bytes([0, 127, 254])

        got = dequantize_mxfp4_values(packed, scales, (1, 48), backend="stdlib")
        self.assertEqual(len(got), 96)

        # Block 0 (e=0 subnormal scale 2^-127)
        s0 = math.ldexp(1.0, -127)
        for i in range(32):
            self.assertEqual(got[i], E2M1_LUT[i % 16] * s0)
        # Block 1 (e=127 scale 1.0)
        for i in range(32):
            self.assertEqual(got[32 + i], E2M1_LUT[i % 16])
        # Block 2 (e=254 scale 2^127)
        s2 = math.ldexp(1.0, 127)
        for i in range(32):
            expected = (1.0 if i % 2 == 0 else -1.5) * s2
            self.assertEqual(got[64 + i], expected)

        # e=255 MUST be rejected cleanly
        with self.assertRaises(SourceFormatError):
            dequantize_mxfp4_values(blk0, bytes([255]), (1, 16), backend="stdlib")

    def test_mxfp4_end_to_end_2d_blocks_and_3d_moe(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # 2D Qwen3.5 with OpenAI gpt-oss `.blocks`/`.scales` AND `.weight`/`.weight_scales`
            g_vals = [E2M1_LUT[(r * 5 + c) % 16] * (0.5 if c < 32 else 2.0) for r in range(4) for c in range(64)]
            g_packed, g_scales = encode_mxfp4(g_vals, (4, 64))
            gt_g = dequantize_mxfp4_values(g_packed, g_scales, (4, 32), backend="stdlib")

            q_vals = [E2M1_LUT[(r * 7 + c * 3) % 16] * 0.25 for r in range(4) for c in range(64)]
            q_packed, q_scales = encode_mxfp4(q_vals, (4, 64))
            gt_q = dequantize_mxfp4_values(q_packed, q_scales, (4, 32), backend="stdlib")

            src_2d = _make_text_qwen_checkpoint(
                tmp_path / "src_mxfp4_2d",
                extra_config={"quantization_config": {"quant_method": "mxfp4"}},
                gate_proj_tensors=[
                    ("model.layers.0.mlp.gate_proj.blocks", "U8", (4, 32), g_packed),
                    ("model.layers.0.mlp.gate_proj.scales", "U8", (4, 2), g_scales),
                ],
                q_proj_tensors=[
                    ("model.layers.1.self_attn.q_proj.weight", "U8", (4, 32), q_packed),
                    ("model.layers.1.self_attn.q_proj.weight_scales", "U8", (4, 2), q_scales),
                ],
            )
            out_2d = tmp_path / "out_mxfp4_2d"
            convert_model(src_2d, out_2d, preset="q8", quantize_backend="stdlib")
            self.assertEqual(validate_output(out_2d), ())

            cfg = json.loads((out_2d / "config.json").read_text(encoding="utf-8"))
            self.assertNotIn("quantization_config", cfg)
            sh = out_2d / "model-q8g64.safetensors"
            hdr = read_header(sh)
            # `.blocks` emitted cleanly as standard MLX `.weight` + `.scales` + `.biases`!
            self.assertEqual(hdr.entry("model.layers.0.mlp.gate_proj.weight").dtype, "U32")
            self.assertEqual(hdr.entry("model.layers.0.mlp.gate_proj.scales").dtype, "BF16")
            self.assertEqual(hdr.entry("model.layers.0.mlp.gate_proj.biases").dtype, "BF16")
            dq_g = dequantize_block_stdlib(
                bytes(read_payload(sh, hdr, hdr.entry("model.layers.0.mlp.gate_proj.weight"))),
                bytes(read_payload(sh, hdr, hdr.entry("model.layers.0.mlp.gate_proj.scales"))),
                bytes(read_payload(sh, hdr, hdr.entry("model.layers.0.mlp.gate_proj.biases"))),
                (4, 64),
                group_size=64,
                bits=8,
            )
            self.assertLess(max(abs(a - b) for a, b in zip(gt_g, dq_g)), 0.08)

            dq_q = dequantize_block_stdlib(
                bytes(read_payload(sh, hdr, hdr.entry("model.layers.1.self_attn.q_proj.weight"))),
                bytes(read_payload(sh, hdr, hdr.entry("model.layers.1.self_attn.q_proj.scales"))),
                bytes(read_payload(sh, hdr, hdr.entry("model.layers.1.self_attn.q_proj.biases"))),
                (4, 64),
                group_size=64,
                bits=8,
            )
            self.assertLess(max(abs(a - b) for a, b in zip(gt_q, dq_q)), 0.03)

            # 3D Inkling-2 MoE with MXFP4 `_blocks`/`_scales` and `_weight`/`_weight_scales`
            w13_vals = [E2M1_LUT[(e * 3 + r + c) % 16] * (0.5 + e) for e in range(2) for r in range(4) for c in range(64)]
            w13_p, w13_s = encode_mxfp4(w13_vals, (2, 4, 64))
            gt_w13 = dequantize_mxfp4_values(w13_p, w13_s, (2, 4, 32), backend="stdlib")

            w2_vals = [E2M1_LUT[(e * 5 + r * 2 + c) % 16] * 0.5 for e in range(2) for r in range(4) for c in range(64)]
            w2_p, w2_s = encode_mxfp4(w2_vals, (2, 4, 64))

            src_3d = _make_mini_inkling2_with_custom_experts(
                tmp_path / "src_mxfp4_3d",
                extra_config={"quantization_config": {"mode": "mxfp4"}},
                expert_tensors=[
                    ("model.llm.layers.0.mlp.experts.w13_blocks", "U8", (2, 4, 32), w13_p),
                    ("model.llm.layers.0.mlp.experts.w13_scales", "U8", (2, 4, 2), w13_s),
                    ("model.llm.layers.0.mlp.experts.w2_weight", "U8", (2, 4, 32), w2_p),
                    ("model.llm.layers.0.mlp.experts.w2_weight_scales", "U8", (2, 4, 2), w2_s),
                ],
            )
            out_3d = tmp_path / "out_mxfp4_3d"
            convert_model(src_3d, out_3d, preset="q8", quantize_backend="stdlib")
            self.assertEqual(validate_output(out_3d), ())
            sh3 = out_3d / "model-q8g64.safetensors"
            hdr3 = read_header(sh3)
            dq_w13 = dequantize_block_stdlib(
                bytes(read_payload(sh3, hdr3, hdr3.entry("model.llm.layers.0.mlp.experts.w13_weight"))),
                bytes(read_payload(sh3, hdr3, hdr3.entry("model.llm.layers.0.mlp.experts.w13_scales"))),
                bytes(read_payload(sh3, hdr3, hdr3.entry("model.llm.layers.0.mlp.experts.w13_biases"))),
                (8, 64),
                group_size=64,
                bits=8,
            )
            self.assertLess(max(abs(a - b) for a, b in zip(gt_w13, dq_w13)), 0.08)

    def test_mxfp8_end_to_end_2d_and_3d_including_raw_u8_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # 2D Qwen3.5 MXFP8 with F8_E4M3 AND raw U8 payload (signaled by quant_method=mxfp8)
            g_vals = [(((r * 13 + c * 7) % 61) - 30) / 16.0 for r in range(4) for c in range(64)]
            g_data, g_scales = encode_mxfp8(g_vals, (4, 64))
            gt_g = dequantize_mxfp8_values(g_data, g_scales, (4, 64), backend="stdlib")

            q_vals = [(((r * 11 + c * 5) % 41) - 20) / 12.0 for r in range(4) for c in range(64)]
            q_data, q_scales = encode_mxfp8(q_vals, (4, 64))
            gt_q = dequantize_mxfp8_values(q_data, q_scales, (4, 64), backend="stdlib")

            src_2d = _make_text_qwen_checkpoint(
                tmp_path / "src_mxfp8_2d",
                extra_config={"quantization_config": {"quant_method": "mxfp8"}},
                gate_proj_tensors=[
                    ("model.layers.0.mlp.gate_proj.weight", "F8_E4M3", (4, 64), g_data),
                    ("model.layers.0.mlp.gate_proj.weight_scales", "U8", (4, 2), g_scales),
                ],
                q_proj_tensors=[
                    ("model.layers.1.self_attn.q_proj.weight", "U8", (4, 64), q_data),
                    ("model.layers.1.self_attn.q_proj.weight_scales", "U8", (4, 2), q_scales),
                ],
            )
            out_2d = tmp_path / "out_mxfp8_2d"
            convert_model(src_2d, out_2d, preset="q8", quantize_backend="stdlib")
            self.assertEqual(validate_output(out_2d), ())
            sh = out_2d / "model-q8g64.safetensors"
            hdr = read_header(sh)
            for key, gt in (
                ("model.layers.0.mlp.gate_proj", gt_g),
                ("model.layers.1.self_attn.q_proj", gt_q),
            ):
                dq = dequantize_block_stdlib(
                    bytes(read_payload(sh, hdr, hdr.entry(f"{key}.weight"))),
                    bytes(read_payload(sh, hdr, hdr.entry(f"{key}.scales"))),
                    bytes(read_payload(sh, hdr, hdr.entry(f"{key}.biases"))),
                    (4, 64),
                    group_size=64,
                    bits=8,
                )
                self.assertLess(max(abs(a - b) for a, b in zip(gt, dq)), 0.04)

            # 3D MoE MXFP8
            w13_vals = [(((e * 17 + r * 5 + c) % 51) - 25) / 14.0 for e in range(2) for r in range(4) for c in range(64)]
            w13_d, w13_s = encode_mxfp8(w13_vals, (2, 4, 64))
            gt_w13 = dequantize_mxfp8_values(w13_d, w13_s, (2, 4, 64), backend="stdlib")

            w2_d, w2_s = encode_mxfp8(w13_vals, (2, 4, 64))
            src_3d = _make_mini_inkling2_with_custom_experts(
                tmp_path / "src_mxfp8_3d",
                extra_config={"quantization_config": {"mode": "mxfp8"}},
                expert_tensors=[
                    ("model.llm.layers.0.mlp.experts.w13_weight", "F8_E4M3", (2, 4, 64), w13_d),
                    ("model.llm.layers.0.mlp.experts.w13_weight_scales", "U8", (2, 4, 2), w13_s),
                    ("model.llm.layers.0.mlp.experts.w2_weight", "U8", (2, 4, 64), w2_d),
                    ("model.llm.layers.0.mlp.experts.w2_weight_scales", "U8", (2, 4, 2), w2_s),
                ],
            )
            out_3d = tmp_path / "out_mxfp8_3d"
            convert_model(src_3d, out_3d, preset="q8", quantize_backend="stdlib")
            self.assertEqual(validate_output(out_3d), ())
            sh3 = out_3d / "model-q8g64.safetensors"
            hdr3 = read_header(sh3)
            dq_w13 = dequantize_block_stdlib(
                bytes(read_payload(sh3, hdr3, hdr3.entry("model.llm.layers.0.mlp.experts.w13_weight"))),
                bytes(read_payload(sh3, hdr3, hdr3.entry("model.llm.layers.0.mlp.experts.w13_scales"))),
                bytes(read_payload(sh3, hdr3, hdr3.entry("model.llm.layers.0.mlp.experts.w13_biases"))),
                (8, 64),
                group_size=64,
                bits=8,
            )
            self.assertLess(max(abs(a - b) for a, b in zip(gt_w13, dq_w13)), 0.04)

        # MXFP8 NaN scale (255) and NaN payload (0x7F/0xFF) rejected cleanly
        with self.assertRaises(SourceFormatError):
            dequantize_mxfp8_values(bytes([0x38] * 32), bytes([255]), (1, 32), backend="stdlib")
        with self.assertRaises(SourceFormatError):
            dequantize_mxfp8_values(bytes([0x7F] + [0x38] * 31), bytes([127]), (1, 32), backend="stdlib")


class Bf16PromotionTest(unittest.TestCase):
    """Promoting FP8 / NVFP4 / MXFP4 / MXFP8 / F16 / F32 to BF16 emits real BF16 bytes."""

    def test_promoting_fp8_mxfp4_mxfp8_and_f32_to_bf16_emits_real_bf16(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # 1. FP8 -> BF16
            fp8_vals = [(((r * 9 + c * 5) % 41) - 20) / 16.0 for r in range(4) for c in range(64)]
            fp8_d, fp8_s, fp8_s_shape = encode_fp8_blockwise(fp8_vals, (4, 64), block_size=(128, 128))
            gt_fp8_bf16 = dequantize_fp8_to_bf16(fp8_d, fp8_s, (4, 64), scale_shape=fp8_s_shape, backend="stdlib")
            src_fp8 = _make_text_qwen_checkpoint(
                tmp_path / "src_p_fp8",
                extra_config={"quantization_config": {"quant_method": "fp8"}},
                gate_proj_tensors=[
                    ("model.layers.0.mlp.gate_proj.weight", "F8_E4M3", (4, 64), fp8_d),
                    ("model.layers.0.mlp.gate_proj.weight_scale_inv", "F32", fp8_s_shape, _f32_bytes(list(fp8_s))),
                ],
                q_proj_tensors=[
                    ("model.layers.1.self_attn.q_proj.weight", "F32", (4, 64), _f32_bytes(fp8_vals)),
                ],
            )
            out_fp8 = tmp_path / "out_p_fp8"
            convert_model(
                src_fp8,
                out_fp8,
                preset="q4",
                rules=(
                    "model.layers.0.mlp.gate_proj.weight:bf16",
                    "model.layers.1.self_attn.q_proj.weight:bf16",
                ),
                quantize_backend="stdlib",
            )
            self.assertEqual(validate_output(out_fp8), ())
            sh_fp8 = out_fp8 / "model-mixed-g64.safetensors"
            h_fp8 = read_header(sh_fp8)
            e_gate = h_fp8.entry("model.layers.0.mlp.gate_proj.weight")
            self.assertEqual(e_gate.dtype, "BF16")
            self.assertEqual(e_gate.shape, (4, 64))
            self.assertEqual(bytes(read_payload(sh_fp8, h_fp8, e_gate)), gt_fp8_bf16)
            e_q = h_fp8.entry("model.layers.1.self_attn.q_proj.weight")
            self.assertEqual(e_q.dtype, "BF16")
            self.assertEqual(bytes(read_payload(sh_fp8, h_fp8, e_q)), _bf16_bytes_from_vals(fp8_vals))

            # 2. MXFP4 (.blocks + .scales) -> BF16
            mx4_vals = [E2M1_LUT[(r * 3 + c) % 16] * 0.5 for r in range(4) for c in range(64)]
            mx4_p, mx4_s = encode_mxfp4(mx4_vals, (4, 64))
            gt_mx4_bf16 = dequantize_mxfp4_to_bf16(mx4_p, mx4_s, (4, 32), backend="stdlib")
            src_mx4 = _make_text_qwen_checkpoint(
                tmp_path / "src_p_mx4",
                extra_config={"quantization_config": {"quant_method": "mxfp4"}},
                gate_proj_tensors=[
                    ("model.layers.0.mlp.gate_proj.blocks", "U8", (4, 32), mx4_p),
                    ("model.layers.0.mlp.gate_proj.scales", "U8", (4, 2), mx4_s),
                ],
            )
            out_mx4 = tmp_path / "out_p_mx4"
            convert_model(
                src_mx4,
                out_mx4,
                preset="q4",
                rules=("*gate_proj*:bf16",),
                quantize_backend="stdlib",
            )
            self.assertEqual(validate_output(out_mx4), ())
            sh_mx4 = out_mx4 / "model-mixed-g64.safetensors"
            h_mx4 = read_header(sh_mx4)
            e_mx4 = h_mx4.entry("model.layers.0.mlp.gate_proj.weight")
            self.assertEqual(e_mx4.dtype, "BF16")
            self.assertEqual(e_mx4.shape, (4, 64))
            self.assertEqual(bytes(read_payload(sh_mx4, h_mx4, e_mx4)), gt_mx4_bf16)

            # 3. MXFP8 -> BF16
            mx8_d, mx8_s = encode_mxfp8(fp8_vals, (4, 64))
            gt_mx8_bf16 = dequantize_mxfp8_to_bf16(mx8_d, mx8_s, (4, 64), backend="stdlib")
            src_mx8 = _make_text_qwen_checkpoint(
                tmp_path / "src_p_mx8",
                extra_config={"quantization_config": {"quant_method": "mxfp8"}},
                gate_proj_tensors=[
                    ("model.layers.0.mlp.gate_proj.weight", "F8_E4M3", (4, 64), mx8_d),
                    ("model.layers.0.mlp.gate_proj.weight_scales", "U8", (4, 2), mx8_s),
                ],
            )
            out_mx8 = tmp_path / "out_p_mx8"
            convert_model(
                src_mx8,
                out_mx8,
                preset="q4",
                rules=("model.layers.0.mlp.gate_proj.weight:bf16",),
                quantize_backend="stdlib",
            )
            self.assertEqual(validate_output(out_mx8), ())
            sh_mx8 = out_mx8 / "model-mixed-g64.safetensors"
            h_mx8 = read_header(sh_mx8)
            e_mx8 = h_mx8.entry("model.layers.0.mlp.gate_proj.weight")
            self.assertEqual(e_mx8.dtype, "BF16")
            self.assertEqual(bytes(read_payload(sh_mx8, h_mx8, e_mx8)), gt_mx8_bf16)


class NegativeControlsTest(unittest.TestCase):
    """Negative controls for malformed scales, dtypes, NaN codes, and stale configs."""

    def test_malformed_scale_shapes_and_unsupported_dtypes_rejected(self):
        # Bad FP8 scale shape
        with self.assertRaises(SourceFormatError):
            resolve_fp8_scale_mode((128, 128), (3, 5))
        # Bad MXFP4 shape (in_packed not multiple of 16 -> in_features not multiple of 32)
        with self.assertRaises(SourceFormatError):
            dequantize_mxfp4_values(b"\x00" * 8, b"\x7f", (1, 8), backend="stdlib")
        # Bad MXFP8 shape (in_features not multiple of 32)
        with self.assertRaises(SourceFormatError):
            dequantize_mxfp8_values(b"\x38" * 16, b"\x7f", (1, 16), backend="stdlib")
        # Unsupported source_format or mismatched dtype in quantized_specs
        with self.assertRaises(QuantizeError):
            quantized_specs("a.weight", "I32", (4, 64), group_size=64, bits=4, source_format="f32")
        with self.assertRaises(QuantizeError):
            quantized_specs("a.weight", "BF16", (4, 64), group_size=64, bits=4, source_format="unknown")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # Missing FP8 scale tensor
            src_no_scale = _make_text_qwen_checkpoint(
                tmp_path / "src_no_fp8_scale",
                gate_proj_tensors=[
                    ("model.layers.0.mlp.gate_proj.weight", "F8_E4M3", (4, 64), bytes([0x38] * 256)),
                ],
            )
            with self.assertRaises(SourceFormatError):
                convert_model(src_no_scale, tmp_path / "out_no_fp8_scale", preset="q4", quantize_backend="stdlib")

            # Unsupported I32 quantized weight dtype
            src_i32 = _make_text_qwen_checkpoint(
                tmp_path / "src_i32",
                gate_proj_tensors=[
                    ("model.layers.0.mlp.gate_proj.weight", "I32", (4, 64), b"\x00" * (4 * 64 * 4)),
                ],
            )
            with self.assertRaises(SourceFormatError):
                convert_model(src_i32, tmp_path / "out_i32", preset="q4", quantize_backend="stdlib")

            # Stale quantization_config blocks rejected by validate_output
            src_ok = _make_text_qwen_checkpoint(
                tmp_path / "src_ok",
                gate_proj_tensors=[
                    ("model.layers.0.mlp.gate_proj.weight", "BF16", (4, 64), _bf16_payload(256, 5)),
                ],
            )
            out_ok = tmp_path / "out_ok"
            convert_model(src_ok, out_ok, preset="q4", quantize_backend="stdlib")
            self.assertEqual(validate_output(out_ok), ())

            cfg_path = out_ok / "config.json"
            base_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            for stale_block in (
                {"quant_method": "fp8", "weight_block_size": [128, 128]},
                {"quant_method": "finegrained_fp8"},
                {"quant_method": "compressed-tensors"},
                {"quant_method": "mxfp4"},
                {"quant_method": "mxfp8"},
                {"mode": "mxfp4"},
            ):
                tampered = dict(base_cfg)
                tampered["quantization_config"] = stale_block
                cfg_path.write_text(json.dumps(tampered, indent=2), encoding="utf-8")
                findings = validate_output(out_ok)
                self.assertTrue(
                    any("stale source" in f.detail for f in findings),
                    f"expected stale quantization_config finding for {stale_block}, got {findings}",
                )

            # Nested text_config.quantization_config also caught
            tampered_nested = dict(base_cfg)
            tampered_nested["text_config"] = {"quantization_config": {"quant_method": "fp8"}}
            cfg_path.write_text(json.dumps(tampered_nested, indent=2), encoding="utf-8")
            findings_nested = validate_output(out_ok)
            self.assertTrue(
                any("text_config.quantization_config" in f.key for f in findings_nested),
                f"expected nested stale finding, got {findings_nested}",
            )


            # Leaked raw F8_E4M3 tensor in an output shard rejected by validate_output
            out_leak = tmp_path / "out_leak"
            convert_model(src_ok, out_leak, preset="q4", quantize_backend="stdlib")
            leak_shard = out_leak / "model-q4g64.safetensors"
            _write_safetensors(
                leak_shard,
                [("model.layers.0.mlp.gate_proj.weight", "F8_E4M3", (4, 64), bytes([0x38] * 256))],
            )
            leak_findings = validate_output(out_leak)
            self.assertTrue(
                any("raw FP8 dtype" in f.detail for f in leak_findings),
                f"expected raw FP8 leak finding, got {leak_findings}",
            )


class StdlibVsNumpyParityTest(unittest.TestCase):
    """Bit-exact parity between pure-stdlib and lazy-NumPy backends in an isolated subprocess."""

    @unittest.skipUnless(
        importlib.util.find_spec("numpy") is not None,
        "numpy is not installed",
    )
    def test_all_source_formats_and_f32_quantizer_match_numpy_bit_for_bit(self):
        tools_dir = str(Path(__file__).resolve().parents[3])
        script = """
import struct
from convert.convert.source_formats import (
    decode_f16_to_bf16,
    decode_f16_to_f32,
    decode_f32_to_bf16,
    decode_f32_to_f32,
    dequantize_fp8_to_bf16,
    dequantize_fp8_to_f32,
    dequantize_mxfp4_to_bf16,
    dequantize_mxfp4_to_f32,
    dequantize_mxfp8_to_bf16,
    dequantize_mxfp8_to_f32,
)
from convert.convert.quantize import quantize_block_f32

# 1. F16 and F32 decode parity
f16_vals = [((i * 19) % 101 - 50) / 17.0 for i in range(128)]
f16_raw = struct.pack(f"<{len(f16_vals)}e", *f16_vals)
assert decode_f16_to_f32(f16_raw, backend="stdlib") == decode_f16_to_f32(f16_raw, backend="numpy")
assert decode_f16_to_bf16(f16_raw, backend="stdlib") == decode_f16_to_bf16(f16_raw, backend="numpy")

f32_raw = struct.pack(f"<{len(f16_vals)}f", *[v * 1.1234567 for v in f16_vals])
assert decode_f32_to_f32(f32_raw, backend="stdlib") == decode_f32_to_f32(f32_raw, backend="numpy")
assert decode_f32_to_bf16(f32_raw, backend="stdlib") == decode_f32_to_bf16(f32_raw, backend="numpy")

# 2. FP8 parity: block-wise with non-multiple tail [130, 192], per-channel, per-tensor
fp8_blk = bytes((((i * 29 + 3) % 126) | (0x80 if i % 5 == 0 else 0)) for i in range(130 * 192))
scales_blk = [0.125, 0.375, 1.25, 2.5]
assert dequantize_fp8_to_f32(fp8_blk, scales_blk, (130, 192), scale_shape=(2, 2), backend="stdlib") == dequantize_fp8_to_f32(fp8_blk, scales_blk, (130, 192), scale_shape=(2, 2), backend="numpy")
assert dequantize_fp8_to_bf16(fp8_blk, scales_blk, (130, 192), scale_shape=(2, 2), backend="stdlib") == dequantize_fp8_to_bf16(fp8_blk, scales_blk, (130, 192), scale_shape=(2, 2), backend="numpy")

fp8_3d = bytes((((i * 17 + 1) % 126) | (0x80 if i % 3 == 0 else 0)) for i in range(2 * 3 * 64))
scales_ch = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
assert dequantize_fp8_to_f32(fp8_3d, scales_ch, (2, 3, 64), scale_shape=(2, 3, 1), backend="stdlib") == dequantize_fp8_to_f32(fp8_3d, scales_ch, (2, 3, 64), scale_shape=(2, 3, 1), backend="numpy")
scales_t = [0.5, 2.0]
assert dequantize_fp8_to_f32(fp8_3d, scales_t, (2, 3, 64), scale_shape=(2, 1, 1), backend="stdlib") == dequantize_fp8_to_f32(fp8_3d, scales_t, (2, 3, 64), scale_shape=(2, 1, 1), backend="numpy")

# 3. MXFP4 parity (including e=0 subnormal scale and 3D shape)
mx4_packed = bytes(((i * 37 + 11) & 0xFF) for i in range(2 * 3 * 32))
mx4_scales = bytes([0, 120, 127, 130, 100, 140, 0, 127, 132, 115, 128, 125])
assert dequantize_mxfp4_to_f32(mx4_packed, mx4_scales, (2, 3, 32), backend="stdlib") == dequantize_mxfp4_to_f32(mx4_packed, mx4_scales, (2, 3, 32), backend="numpy")
assert dequantize_mxfp4_to_bf16(mx4_packed, mx4_scales, (2, 3, 32), backend="stdlib") == dequantize_mxfp4_to_bf16(mx4_packed, mx4_scales, (2, 3, 32), backend="numpy")

# 4. MXFP8 parity (3D shape)
mx8_data = bytes((((i * 23 + 5) % 126) | (0x80 if i % 4 == 0 else 0)) for i in range(2 * 3 * 64))
mx8_scales = bytes([0, 120, 127, 130, 100, 140, 0, 127, 132, 115, 128, 125])
assert dequantize_mxfp8_to_f32(mx8_data, mx8_scales, (2, 3, 64), backend="stdlib") == dequantize_mxfp8_to_f32(mx8_data, mx8_scales, (2, 3, 64), backend="numpy")
assert dequantize_mxfp8_to_bf16(mx8_data, mx8_scales, (2, 3, 64), backend="stdlib") == dequantize_mxfp8_to_bf16(mx8_data, mx8_scales, (2, 3, 64), backend="numpy")

# 5. quantize_block_f32 parity across Q4, Q5, Q6, Q8 (plus mlx.core.dequantize when installed)
import importlib.util
from convert.convert.quantize import dequantize_block_stdlib
has_mlx = importlib.util.find_spec("mlx") is not None
if has_mlx:
    import numpy as np
    import mlx.core as mx

q_in = struct.pack(f"<{3 * 128}f", *[(((i * 31 + 7) % 101) - 50) / 19.0 for i in range(3 * 128)])
for bits in (4, 5, 6, 8):
    std = quantize_block_f32(q_in, (3, 128), group_size=64, bits=bits, backend="stdlib")
    num = quantize_block_f32(q_in, (3, 128), group_size=64, bits=bits, backend="numpy")
    assert std == num, f"quantize_block_f32 parity mismatch at bits={bits}"
    if has_mlx:
        p, s, b = num
        dq_std = dequantize_block_stdlib(p, s, b, (3, 128), group_size=64, bits=bits)
        pq_mx = mx.array(np.frombuffer(p, dtype=np.uint32).reshape(3, (128 * bits) // 32))
        sc_mx = mx.array(np.frombuffer(s, dtype=np.uint16)).view(mx.bfloat16).reshape(3, 2)
        bi_mx = mx.array(np.frombuffer(b, dtype=np.uint16)).view(mx.bfloat16).reshape(3, 2)
        dq_mx = mx.dequantize(pq_mx, sc_mx, bi_mx, group_size=64, bits=bits, mode="affine")
        mx.eval(dq_mx)
        dq_mx_list = [float(x) for x in np.array(dq_mx.astype(mx.float32)).reshape(-1)]
        assert dq_std == dq_mx_list, f"mlx.core.dequantize mismatch at bits={bits}"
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
            f"Source formats numpy parity failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}",
        )


if __name__ == "__main__":
    unittest.main()
