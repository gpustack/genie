"""End-to-end tests for `inkling2_loop` (Inkling-2-Mini) NVFP4 conversion and DFlash2 bundling.

Exercises:
- `manifest_inkling2.toml` parsing, classification, and vision/prediction guards
- Auto-detection of `inkling2_loop` from `config.json` without `--manifest`
- End-to-end synthetic NVFP4 (`amax / outer_scale_denominator` AND `weight_scale_2`)
  conversion across `q4-dynamic`, `q5-dynamic`, `q6-dynamic`, `q8-dynamic`, and
  uniform `q4`/`q5`/`q8`
- 3D MoE expert quantization accuracy against NVFP4 ground truth
- Strict BF16/FP32 preservation of router, loop controllers, attn_res, sconv,
  l2_clip, attn_sink_proj, rel_logits_proj, norms, and vision tower
- MLX-compatible `config.json` with source `modelopt`/`NVFP4` block removed
- `--bundle-drafter` local and mocked HF repo bundling into `<out>/dflash2/`
- Negative controls (missing companions, stale NVFP4 config, tampered 3D shapes,
  forbidden `--hadamard` and NVFP4-to-BF16 demotion)
"""

import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from convert.cli import build_parser
from convert.convert.classify import classify_keys
from convert.convert.drive import DriveError, convert_model
from convert.convert.manifest import (
    INKLING2_MANIFEST_PATH,
    INKLING2_MODEL_TYPE,
    INKLING2_QUANTIZED_CLASSES,
    ManifestError,
    default_manifest_path_for_config,
    load as load_manifest,
    resolve_precision_plan,
    validate_against_keys,
)
from convert.convert.nvfp4 import (
    DEFAULT_OUTER_SCALE_DENOMINATOR,
    Nvfp4Error,
    dequantize_nvfp4_values,
    encode_nvfp4,
)
from convert.convert.profile import (
    INKLING2_ARCHITECTURE,
    INKLING2_CRATE_PATH,
    ConfigError,
    classification_from_index,
    is_inkling2_config,
    load_config,
)
from convert.convert.quantize import dequantize_block_stdlib, f32_to_bf16_u16
from convert.convert.reader import read_header, read_payload
from convert.convert.validate import validate_output

from .test_mixed_precision import _bf16_payload, _write_safetensors
from .test_speculator import _build_speculator_dir


def _f32_payload(values: list[float]) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def _build_mini_inkling2_checkpoint(
    root: Path,
    *,
    num_layers: int = 3,
    num_experts: int = 4,
    hidden_size: int = 64,
    intermediate_size: int = 64,
    outer_scale_style: str = "amax",  # "amax" | "scale_2"
    cross_shard_scales: bool = False,
    vision_prefix: str = "model.visual.",
) -> tuple[Path, dict[str, list[float]]]:
    """Build a synthetic `inkling2_loop` NVFP4 checkpoint matching official tensor layout.

    Returns `(checkpoint_dir, ground_truth_nvfp4_f32)` mapping each NVFP4 expert
    weight key to its exact dequantized float32 values.
    """
    root.mkdir(parents=True, exist_ok=True)
    config = {
        "architectures": [INKLING2_ARCHITECTURE],
        "model_type": INKLING2_MODEL_TYPE,
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "NVFP4",
        },
        "text_config": {
            "num_hidden_layers": num_layers,
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "n_routed_experts": num_experts,
            "num_experts_per_tok": 2,
            "vocab_size": 16,
            "local_layer_ids": list(range(num_layers - 1)),
            "loop_config": {
                "core_start": 1,
                "core_end": 2,
                "num_passes": 3,
                "gate_rank": 8,
            },
            "quantization_config": {
                "quant_method": "modelopt",
                "quant_algo": "NVFP4",
            },
        },
        "vision_config": {
            "hidden_size": 32,
            "patch_size": 14,
        },
    }
    (root / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    for fname in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        (root / fname).write_text("{}", encoding="utf-8")

    shard1: list[tuple[str, str, tuple[int, ...], bytes]] = []
    shard2: list[tuple[str, str, tuple[int, ...], bytes]] = []
    ground_truth: dict[str, list[float]] = {}

    # Embeddings, unembed, global norms, attn_res, middle-cycle cross-pass queries.
    shard1.extend([
        ("model.llm.embed.weight", "BF16", (16, hidden_size), _bf16_payload(16 * hidden_size, 1)),
        ("model.llm.embed_norm.weight", "BF16", (hidden_size,), _bf16_payload(hidden_size, 2)),
        ("model.llm.norm.weight", "BF16", (hidden_size,), _bf16_payload(hidden_size, 3)),
        ("model.llm.unembed.weight", "BF16", (16, hidden_size), _bf16_payload(16 * hidden_size, 4)),
        ("model.llm.attn_res.output_query", "F32", (hidden_size,), _f32_payload([0.1] * hidden_size)),
        ("model.llm.middle_cycle_cross_pass_queries", "BF16", (2, hidden_size), _bf16_payload(2 * hidden_size, 5)),
        ("model.llm.middle_cycle_cross_pass_kv_queries", "BF16", (2, hidden_size), _bf16_payload(2 * hidden_size, 6)),
    ])

    for layer_idx in range(num_layers):
        p = f"model.llm.layers.{layer_idx}"
        # Attention projections (quantized)
        shard1.extend([
            (f"{p}.attn.wq_du.weight", "BF16", (hidden_size, hidden_size), _bf16_payload(hidden_size * hidden_size, 10 + layer_idx)),
            (f"{p}.attn.wk_dv.weight", "BF16", (32, hidden_size), _bf16_payload(32 * hidden_size, 20 + layer_idx)),
            (f"{p}.attn.wv_dv.weight", "BF16", (32, hidden_size), _bf16_payload(32 * hidden_size, 30 + layer_idx)),
            (f"{p}.attn.wo_ud.weight", "BF16", (hidden_size, hidden_size), _bf16_payload(hidden_size * hidden_size, 40 + layer_idx)),
            (f"{p}.attn.wr_du.weight", "BF16", (32, hidden_size), _bf16_payload(32 * hidden_size, 50 + layer_idx)),
            (f"{p}.attn.gate_attn.weight", "BF16", (hidden_size, hidden_size), _bf16_payload(hidden_size * hidden_size, 60 + layer_idx)),
        ])
        # Preserved layer norms, sconv, l2_clip, attn_sink_proj, rel_logits_proj, router gate
        shard1.extend([
            (f"{p}.attn_norm.weight", "BF16", (hidden_size,), _bf16_payload(hidden_size, 70 + layer_idx)),
            (f"{p}.mlp_norm.weight", "BF16", (hidden_size,), _bf16_payload(hidden_size, 75 + layer_idx)),
            (f"{p}.attn_sconv.weight", "BF16", (hidden_size, 4), _bf16_payload(hidden_size * 4, 80 + layer_idx)),
            (f"{p}.mlp_sconv.weight", "BF16", (hidden_size, 4), _bf16_payload(hidden_size * 4, 85 + layer_idx)),
            (f"{p}.attn.k_sconv.static_w", "BF16", (2, 4), _bf16_payload(8, 86 + layer_idx)),
            (f"{p}.attn.k_sconv.weight_proj", "BF16", (8, hidden_size), _bf16_payload(8 * hidden_size, 87 + layer_idx)),
            (f"{p}.attn.v_sconv.static_w", "BF16", (2, 4), _bf16_payload(8, 88 + layer_idx)),
            (f"{p}.attn.v_sconv.weight_proj", "BF16", (8, hidden_size), _bf16_payload(8 * hidden_size, 89 + layer_idx)),
            (f"{p}.attn.q_l2_clip.scale", "F32", (4,), _f32_payload([1.0, 1.1, 0.9, 1.2])),
            (f"{p}.attn.rel_l2_clip.scale", "F32", (4,), _f32_payload([0.8, 0.9, 1.0, 1.1])),
            (f"{p}.attn.attn_sink_proj.weight", "BF16", (4, hidden_size), _bf16_payload(4 * hidden_size, 90 + layer_idx)),
            (f"{p}.attn.rel_logits_proj.proj", "BF16", (8, 16), _bf16_payload(128, 91 + layer_idx)),
            (f"{p}.mlp.gate.weight", "BF16", (num_experts, hidden_size), _bf16_payload(num_experts * hidden_size, 92 + layer_idx)),
            (f"{p}.mlp.gate.bias", "F32", (num_experts,), _f32_payload([0.05 * e for e in range(num_experts)])),
            (f"model.llm.attn_res.mlp_queries.{layer_idx}", "F32", (hidden_size,), _f32_payload([0.2] * hidden_size)),
        ])
        if layer_idx > 0:
            shard1.append(
                (f"model.llm.attn_res.attn_queries.{layer_idx - 1}", "F32", (hidden_size,), _f32_payload([0.3] * hidden_size))
            )
        # Core loop controllers (on layer 1, matching core_start=1, core_end=2)
        if layer_idx == 1:
            for cname in ("attn", "mlp", "k", "v"):
                shard1.extend([
                    (f"{p}.controllers.{cname}.down_weight", "BF16", (8, hidden_size), _bf16_payload(8 * hidden_size, 100)),
                    (f"{p}.controllers.{cname}.forget_weight", "BF16", (hidden_size, 8), _bf16_payload(hidden_size * 8, 101)),
                    (f"{p}.controllers.{cname}.gain_weight", "BF16", (hidden_size, 8), _bf16_payload(hidden_size * 8, 102)),
                ])

        # NVFP4 3D MoE experts: w13_weight [E, 2*inter, hidden//2], w2_weight [E, hidden, inter//2]
        for w_name, out_dim, in_dim, salt in (
            ("w13_weight", 2 * intermediate_size, hidden_size, 200 + layer_idx),
            ("w2_weight", hidden_size, intermediate_size, 300 + layer_idx),
        ):
            w_key = f"{p}.mlp.experts.{w_name}"
            raw_vals = [
                (((e * 17 + r * 31 + c * 13 + salt) % 61) - 30) / (15.0 + e * 3.0)
                for e in range(num_experts)
                for r in range(out_dim)
                for c in range(in_dim)
            ]
            packed_u8, scales_fp8, amaxes = encode_nvfp4(
                raw_vals, (num_experts, out_dim, in_dim)
            )
            packed_shape = (num_experts, out_dim, in_dim // 2)
            scale_shape = (num_experts, out_dim, in_dim // 16)
            ground_truth[w_key] = dequantize_nvfp4_values(
                packed_u8, scales_fp8, packed_shape, amax=amaxes, backend="stdlib"
            )

            shard1.append((w_key, "U8", packed_shape, packed_u8))
            scale_target = shard2 if cross_shard_scales else shard1
            scale_target.append((f"{w_key}_scale", "F8_E4M3", scale_shape, scales_fp8))
            if outer_scale_style == "amax":
                scale_target.append((f"{w_key}_amax", "F32", (num_experts,), _f32_payload(list(amaxes))))
                scale_target.append(
                    (
                        f"{w_key}_outer_scale_denominator",
                        "F32",
                        (1,),
                        _f32_payload([DEFAULT_OUTER_SCALE_DENOMINATOR]),
                    )
                )
            elif outer_scale_style == "scale_2":
                s2 = [a / DEFAULT_OUTER_SCALE_DENOMINATOR for a in amaxes]
                scale_target.append((f"{w_key}_scale_2", "F32", (num_experts,), _f32_payload(s2)))
            else:
                raise ValueError(outer_scale_style)

    # Vision tower (strictly preserved in BF16) + excluded mtp.* tensor
    shard2.append(
        (f"{vision_prefix}backbone.embeddings.patch_embedding.weight", "BF16", (32, 64), _bf16_payload(32 * 64, 401))
    )
    shard2.append(
        (f"{vision_prefix}proj_out.weight", "BF16", (hidden_size, 64), _bf16_payload(hidden_size * 64, 402))
    )
    shard2.append(("mtp.layers.0.fc.weight", "BF16", (8, hidden_size), _bf16_payload(8 * hidden_size, 403)))

    s1_name = "model-00001-of-00002.safetensors"
    s2_name = "model-00002-of-00002.safetensors"
    _write_safetensors(root / s1_name, shard1)
    _write_safetensors(root / s2_name, shard2)
    weight_map = {name: s1_name for name, _, _, _ in shard1}
    weight_map.update({name: s2_name for name, _, _, _ in shard2})
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )
    return root, ground_truth


class Inkling2ManifestAndClassificationTest(unittest.TestCase):
    """Manifest parsing, auto-selection, and classification guards for `inkling2_loop`."""

    def test_committed_inkling2_manifest_loads_with_expected_classes(self):
        m = load_manifest(INKLING2_MANIFEST_PATH)
        self.assertEqual(m.model_type, INKLING2_MODEL_TYPE)
        self.assertEqual(m.mode, "affine")
        self.assertEqual(m.bits, 4)
        self.assertEqual(m.group_size, 64)
        self.assertEqual(
            tuple(name for name, _ in m.quantized), INKLING2_QUANTIZED_CLASSES
        )
        self.assertTrue(m.exclude)

        self.assertEqual(
            default_manifest_path_for_config({"model_type": "inkling2_loop"}),
            INKLING2_MANIFEST_PATH,
        )
        self.assertNotEqual(
            default_manifest_path_for_config({"model_type": "qwen3_5"}),
            INKLING2_MANIFEST_PATH,
        )

    def test_classification_splits_experts_attention_preserved_and_excluded_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, _ = _build_mini_inkling2_checkpoint(Path(tmp) / "src")
            wm = json.loads((src / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
            keys = tuple(wm)

        m = load_manifest(INKLING2_MANIFEST_PATH)
        validate_against_keys(m, keys)
        cls = classify_keys(keys, m)

        # Quantized: 2 embed/unembed + 3 layers * (6 attn + 2 experts) = 26
        self.assertEqual(len(cls.quantized), 26)
        self.assertIn("model.llm.layers.0.mlp.experts.w13_weight", cls.quantized)
        self.assertIn("model.llm.layers.0.mlp.experts.w2_weight", cls.quantized)
        self.assertIn("model.llm.layers.0.attn.wq_du.weight", cls.quantized)
        self.assertIn("model.llm.layers.0.attn.gate_attn.weight", cls.quantized)

        # Preserved: router, controllers, attn_res, sconv, l2_clip, sink/rel, norms, vision
        for must_preserve in (
            "model.llm.layers.0.mlp.gate.weight",
            "model.llm.layers.0.mlp.gate.bias",
            "model.llm.layers.1.controllers.attn.down_weight",
            "model.llm.layers.1.controllers.mlp.gain_weight",
            "model.llm.layers.1.controllers.v.forget_weight",
            "model.llm.attn_res.output_query",
            "model.llm.attn_res.mlp_queries.0",
            "model.llm.layers.0.attn_sconv.weight",
            "model.llm.layers.0.attn.k_sconv.weight_proj",
            "model.llm.layers.0.attn.q_l2_clip.scale",
            "model.llm.layers.0.attn.attn_sink_proj.weight",
            "model.llm.layers.0.attn.rel_logits_proj.proj",
            "model.visual.proj_out.weight",
        ):
            self.assertIn(must_preserve, cls.preserved)
            self.assertNotIn(must_preserve, cls.quantized)

        # Excluded: mtp.* and all NVFP4 companion scale/amax/denom keys
        self.assertIn("mtp.layers.0.fc.weight", cls.excluded)
        self.assertIn("model.llm.layers.0.mlp.experts.w13_weight_scale", cls.excluded)
        self.assertIn("model.llm.layers.0.mlp.experts.w13_weight_amax", cls.excluded)
        self.assertIn(
            "model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator",
            cls.excluded,
        )

    def test_vision_guards_block_all_three_vision_prefixes(self):
        m = load_manifest(INKLING2_MANIFEST_PATH)
        for prefix in ("model.visual.", "model.vision.", "vision_tower."):
            with self.subTest(prefix=prefix):
                with tempfile.TemporaryDirectory() as tmp:
                    src, _ = _build_mini_inkling2_checkpoint(
                        Path(tmp) / "src", vision_prefix=prefix
                    )
                    wm = json.loads(
                        (src / "model.safetensors.index.json").read_text(encoding="utf-8")
                    )["weight_map"]
                    cls = classify_keys(tuple(wm), m)
                    self.assertTrue(
                        any(k.startswith(prefix) for k in cls.preserved)
                    )
                    with self.assertRaises(ManifestError):
                        resolve_precision_plan(cls, m, rules=(f"{prefix}*:8",))


class Inkling2EndToEndConversionTest(unittest.TestCase):
    """Full end-to-end conversion of synthetic `inkling2_loop` NVFP4 checkpoints."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.source, self.ground_truth = _build_mini_inkling2_checkpoint(
            self.tmp / "src_inkling2",
            cross_shard_scales=True,
        )

    def test_q4_q5_q6_q8_dynamic_end_to_end_conversion_and_accuracy(self):
        expectations = {
            "q4-dynamic": (4, 6, 8, False),   # (base/moe, attn, embed/unembed, embed_bf16)
            "q5-dynamic": (5, 8, 8, False),
            "q6-dynamic": (6, 8, 8, False),
            "q8-dynamic": (8, 8, None, True),
        }
        moe_errors: dict[int, float] = {}

        for preset, (base_bits, attn_bits, emb_bits, emb_is_bf16) in expectations.items():
            with self.subTest(preset=preset):
                out = self.tmp / f"out_{preset}"
                # Note: manifest_path omitted -> auto-detects inkling2_loop!
                summary = convert_model(
                    self.source,
                    out,
                    preset=preset,
                    quantize_backend="stdlib",
                )
                self.assertEqual(validate_output(out), (), f"{preset} validation failed")

                cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
                index = json.loads((out / "index.json").read_text(encoding="utf-8"))
                profile = json.loads((out / "profile.json").read_text(encoding="utf-8"))

                # Source modelopt/NVFP4 block MUST be removed cleanly.
                self.assertNotIn("quantization_config", cfg)
                self.assertNotIn("quantization_config", cfg["text_config"])
                self.assertEqual(cfg["quantization"]["mode"], "affine")
                self.assertEqual(cfg["quantization"]["bits"], base_bits)
                self.assertEqual(cfg["quantization"]["group_size"], 64)

                # Profile metadata matches inkling2_loop.
                self.assertEqual(profile["architecture"], INKLING2_ARCHITECTURE)
                self.assertEqual(profile["model_type"], INKLING2_MODEL_TYPE)
                self.assertEqual(profile["crate_path"], INKLING2_CRATE_PATH)
                self.assertEqual(profile["text_config"]["n_routed_experts"], 4)
                self.assertEqual(profile["text_config"]["local_attention_layers"], 2)
                self.assertEqual(profile["text_config"]["global_attention_layers"], 1)
                self.assertEqual(profile["text_config"]["loop_config"]["num_passes"], 3)
                self.assertEqual(profile["one_time_transforms"], [])

                # Recover classification from emitted index alone.
                recovered = classification_from_index(index)
                self.assertEqual(
                    len(recovered.quantized),
                    summary["quantized_modules"],
                )

                # Verify emitted tensor shapes and precision overrides on disk.
                shard1_name = index["weight_map"]["model.llm.layers.0.mlp.experts.w13_weight"]
                shard1_path = out / shard1_name
                hdr = read_header(shard1_path)

                # 3D MoE w13_weight [4, 128, 64] -> packed [4, 128, (64*bits)//32], scales/biases [4, 128, 1]
                w13_entry = hdr.entry("model.llm.layers.0.mlp.experts.w13_weight")
                s13_entry = hdr.entry("model.llm.layers.0.mlp.experts.w13_scales")
                b13_entry = hdr.entry("model.llm.layers.0.mlp.experts.w13_biases")
                self.assertEqual(w13_entry.dtype, "U32")
                self.assertEqual(w13_entry.shape, (4, 128, (64 * base_bits) // 32))
                self.assertEqual(s13_entry.dtype, "BF16")
                self.assertEqual(s13_entry.shape, (4, 128, 1))
                self.assertEqual(b13_entry.dtype, "BF16")
                self.assertEqual(b13_entry.shape, (4, 128, 1))

                # NVFP4 companion tensors must NOT appear in output weight_map.
                self.assertNotIn("model.llm.layers.0.mlp.experts.w13_weight_scale", index["weight_map"])
                self.assertNotIn("model.llm.layers.0.mlp.experts.w13_weight_amax", index["weight_map"])
                self.assertNotIn("mtp.layers.0.fc.weight", index["weight_map"])

                # Attention projection precision
                wq_entry = hdr.entry("model.llm.layers.0.attn.wq_du.weight")
                self.assertEqual(wq_entry.dtype, "U32")
                self.assertEqual(wq_entry.shape, (64, (64 * attn_bits) // 32))

                # Embed / unembed precision
                emb_entry = hdr.entry("model.llm.embed.weight")
                if emb_is_bf16:
                    self.assertEqual(emb_entry.dtype, "BF16")
                    self.assertEqual(emb_entry.shape, (16, 64))
                    self.assertIs(cfg["quantization"]["model.llm.embed"], False)
                else:
                    self.assertEqual(emb_entry.dtype, "U32")
                    self.assertEqual(emb_entry.shape, (16, (64 * emb_bits) // 32))

                # Strictly preserved tensors keep original dtype/shape with no scales.
                for key, expected_dtype in (
                    ("model.llm.layers.0.mlp.gate.weight", "BF16"),
                    ("model.llm.layers.0.mlp.gate.bias", "F32"),
                    ("model.llm.layers.1.controllers.attn.down_weight", "BF16"),
                    ("model.llm.attn_res.output_query", "F32"),
                    ("model.llm.layers.0.attn_sconv.weight", "BF16"),
                    ("model.llm.layers.0.attn.q_l2_clip.scale", "F32"),
                    ("model.llm.layers.0.attn.attn_sink_proj.weight", "BF16"),
                ):
                    self.assertEqual(hdr.entry(key).dtype, expected_dtype)
                    if key.endswith(".weight"):
                        self.assertNotIn(
                            key[: -len(".weight")] + ".scales",
                            index["weight_map"],
                        )
                    elif key.endswith("_weight"):
                        self.assertNotIn(
                            key[: -len("_weight")] + "_scales",
                            index["weight_map"],
                        )

                # Verify numerical reconstruction of 3D NVFP4 -> affine quantized w13_weight!
                deq_w13 = dequantize_block_stdlib(
                    bytes(read_payload(shard1_path, hdr, w13_entry)),
                    bytes(read_payload(shard1_path, hdr, s13_entry)),
                    bytes(read_payload(shard1_path, hdr, b13_entry)),
                    (4 * 128, 64),
                    group_size=64,
                    bits=base_bits,
                )
                ref = self.ground_truth["model.llm.layers.0.mlp.experts.w13_weight"]
                max_err = max(abs(a - b) for a, b in zip(ref, deq_w13))
                moe_errors[base_bits] = max_err

        # Higher bit-widths strictly improve MoE reconstruction error against NVFP4 source.
        self.assertLess(moe_errors[8], moe_errors[6])
        self.assertLess(moe_errors[6], moe_errors[5])
        self.assertLess(moe_errors[5], moe_errors[4])
        self.assertLess(moe_errors[8], 0.025)

    def test_modelopt_weight_scale_2_variant_matches_amax_variant_bit_for_bit(self):
        src_s2, gt_s2 = _build_mini_inkling2_checkpoint(
            self.tmp / "src_scale2", outer_scale_style="scale_2"
        )
        self.assertEqual(gt_s2, self.ground_truth)

        out_amax = self.tmp / "out_amax_q5"
        out_s2 = self.tmp / "out_s2_q5"
        convert_model(self.source, out_amax, preset="q5", quantize_backend="stdlib")
        convert_model(src_s2, out_s2, preset="q5", quantize_backend="stdlib")

        self.assertEqual(validate_output(out_amax), ())
        self.assertEqual(validate_output(out_s2), ())

        key = "model.llm.layers.0.mlp.experts.w13_weight"
        s1_a = out_amax / "model-00001-of-00002-q5g64.safetensors"
        s1_b = out_s2 / "model-00001-of-00002-q5g64.safetensors"
        h_a, h_b = read_header(s1_a), read_header(s1_b)
        self.assertEqual(
            read_payload(s1_a, h_a, h_a.entry(key)),
            read_payload(s1_b, h_b, h_b.entry(key)),
        )

    def test_bundle_drafter_local_and_cli_and_hf_repo(self):
        drafter_dir = _build_speculator_dir(self.tmp / "Inkling-2-Mini-DFlash2")
        out = self.tmp / "out_with_drafter"

        # CLI parsing and execution with --bundle-drafter
        parser = build_parser()
        parsed = parser.parse_args(
            [
                "convert",
                "--source",
                str(self.source),
                "--out",
                str(out),
                "--preset",
                "q5-dynamic",
                "--bundle-drafter",
                str(drafter_dir),
            ]
        )
        self.assertEqual(parsed.bundle_drafter, str(drafter_dir))

        # Run CLI in an isolated subprocess so auto-detected MLX/numpy never
        # pollutes sys.modules of the stdlib-only light-lane test runner.
        tools_dir = str(Path(__file__).resolve().parents[3])
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "convert.cli",
                "convert",
                "--source",
                str(self.source),
                "--out",
                str(out),
                "--preset",
                "q5-dynamic",
                "--bundle-drafter",
                str(drafter_dir),
            ],
            env={**os.environ, "PYTHONPATH": tools_dir},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"CLI convert failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}",
        )
        self.assertTrue((out / "dflash2" / "config.json").is_file())
        self.assertTrue((out / "dflash2" / "model.safetensors").is_file())
        self.assertEqual(validate_output(out), ())

        index = json.loads((out / "index.json").read_text(encoding="utf-8"))
        profile = json.loads((out / "profile.json").read_text(encoding="utf-8"))
        self.assertEqual(index["metadata"]["drafter"]["path"], "dflash2")
        self.assertEqual(index["metadata"]["drafter"]["source"], "Inkling-2-Mini-DFlash2")
        self.assertEqual(profile["drafter"], index["metadata"]["drafter"])
        self.assertNotIn(str(self.tmp), json.dumps(profile["drafter"]))

        # Validator rejects corrupted bundled drafter.
        (out / "dflash2" / "config.json").unlink()
        findings = validate_output(out)
        self.assertTrue(
            any(f.file == "dflash2" and "config.json" in f.detail for f in findings),
            f"expected dflash2 config finding, got: {findings}",
        )

        # Mocked HF repo ID `incoai/Inkling-2-Mini-DFlash2`
        out_hf = self.tmp / "out_hf_drafter"
        fake_hub = mock.MagicMock()
        fake_hub.snapshot_download.return_value = str(drafter_dir)
        real_import = __import__("importlib").import_module

        def _fake_import(name):
            if name == "huggingface_hub":
                return fake_hub
            return real_import(name)

        with (
            mock.patch.dict(
                os.environ, {"HF_TOKEN": "", "HUGGING_FACE_HUB_TOKEN": ""}, clear=False
            ),
            mock.patch(
                "convert.convert.speculator.importlib.import_module",
                side_effect=_fake_import,
            ),
        ):
            summary = convert_model(
                self.source,
                out_hf,
                preset="q4-dynamic",
                bundle_drafter="incoai/Inkling-2-Mini-DFlash2",
                quantize_backend="stdlib",
            )
        fake_hub.snapshot_download.assert_called_once_with(
            repo_id="incoai/Inkling-2-Mini-DFlash2"
        )
        self.assertEqual(summary["drafter"]["source"], "incoai/Inkling-2-Mini-DFlash2")
        self.assertEqual(validate_output(out_hf), ())

    def test_negative_controls_for_inkling2_and_validator(self):
        # 1. --hadamard refused cleanly on inkling2_loop
        with self.assertRaises(DriveError) as caught:
            convert_model(
                self.source,
                self.tmp / "out_had",
                preset="q4",
                hadamard=True,
                quantize_backend="stdlib",
            )
        self.assertIn("inkling2_loop", str(caught.exception))
        self.assertFalse((self.tmp / "out_had").exists())

        # 2. Promoting an NVFP4 U8 expert weight to :bf16 emits real BF16 bytes (never leaks raw U8)
        out_nvfp4_bf16 = self.tmp / "out_nvfp4_bf16"
        convert_model(
            self.source,
            out_nvfp4_bf16,
            preset="q4",
            rules=("*w13_weight:bf16",),
            quantize_backend="stdlib",
        )
        self.assertEqual(validate_output(out_nvfp4_bf16), ())
        idx_bf16 = json.loads((out_nvfp4_bf16 / "index.json").read_text(encoding="utf-8"))
        w13_key = "model.llm.layers.0.mlp.experts.w13_weight"
        s1_bf16 = out_nvfp4_bf16 / idx_bf16["weight_map"][w13_key]
        h_bf16 = read_header(s1_bf16)
        e_bf16 = h_bf16.entry(w13_key)
        self.assertEqual(e_bf16.dtype, "BF16")
        self.assertEqual(e_bf16.shape, (4, 128, 64))
        self.assertNotIn("model.llm.layers.0.mlp.experts.w13_scales", idx_bf16["weight_map"])
        raw_u16 = struct.unpack(
            f"<{4 * 128 * 64}H", read_payload(s1_bf16, h_bf16, e_bf16)
        )
        expected_u16 = tuple(f32_to_bf16_u16(v) for v in self.ground_truth[w13_key])
        self.assertEqual(raw_u16, expected_u16)

        # 3. Missing NVFP4 companion scale tensor fails before writing shards
        broken_src = self.tmp / "src_missing_scale"
        _build_mini_inkling2_checkpoint(broken_src)
        idx_path = broken_src / "model.safetensors.index.json"
        idx_doc = json.loads(idx_path.read_text(encoding="utf-8"))
        del idx_doc["weight_map"]["model.llm.layers.0.mlp.experts.w13_weight_scale"]
        idx_path.write_text(json.dumps(idx_doc, indent=2), encoding="utf-8")
        with self.assertRaises(Nvfp4Error):
            convert_model(
                broken_src,
                self.tmp / "out_missing_scale",
                preset="q4",
                quantize_backend="stdlib",
            )

        # 4. Validator rejects stale modelopt/NVFP4 quantization_config and bad 3D override
        out_tamper = self.tmp / "out_tamper"
        convert_model(self.source, out_tamper, preset="q4-dynamic", quantize_backend="stdlib")
        self.assertEqual(validate_output(out_tamper), ())

        cfg_path = out_tamper / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg["quantization_config"] = {"quant_method": "modelopt", "quant_algo": "NVFP4"}
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        findings = validate_output(out_tamper)
        self.assertTrue(
            any("modelopt/NVFP4" in f.detail for f in findings),
            f"expected stale NVFP4 finding, got: {findings}",
        )

        # Restore config and tamper index.json to misreport 3D w13_weight bit-width (4 -> 8)
        del cfg["quantization_config"]
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        index_path = out_tamper / "index.json"
        idx = json.loads(index_path.read_text(encoding="utf-8"))
        idx["metadata"]["quantization"]["overrides"][
            "model.llm.layers.0.mlp.experts.w13"
        ] = {"bits": 8, "group_size": 64}
        index_path.write_text(json.dumps(idx, indent=2), encoding="utf-8")
        findings_3d = validate_output(out_tamper)
        self.assertTrue(
            any(
                "w13_weight" in f.key and "packed weight shape" in f.detail
                for f in findings_3d
            ),
            f"expected 3D packed shape mismatch finding, got: {findings_3d}",
        )

        # 5. Config gate rejects malformed inkling2_loop config
        bad_cfg = self.tmp / "bad_ink2_config.json"
        bad_cfg.write_text(
            json.dumps(
                {
                    "architectures": [INKLING2_ARCHITECTURE],
                    "model_type": "wrong_type",
                }
            ),
            encoding="utf-8",
        )
        with self.assertRaises(ConfigError):
            load_config(bad_cfg)
        self.assertTrue(
            is_inkling2_config(load_config(self.source / "config.json"))
        )


if __name__ == "__main__":
    unittest.main()
