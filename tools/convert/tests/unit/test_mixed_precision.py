"""Mixed-precision presets, --rule overrides, MLX config.json + index.json, and validation.

All tests run purely with Python stdlib (`quantize_backend="stdlib"`) on
minimal synthetic checkpoints. No native runtime is loaded.
"""

import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from convert.cli import build_parser, main
from convert.convert.classify import classify_keys, load_keys
from convert.convert.drive import RUNTIME_FILES, convert_model
from convert.convert.manifest import (
    ManifestError,
    load as load_manifest,
    parse_rule,
    resolve_precision_plan,
)
from convert.convert.profile import ConfigError, load_config
from convert.convert.quantize import f32_to_bf16_u16
from convert.convert.reader import read_header
from convert.convert.validate import validate_output


def _bf16_payload(count: int, salt: int = 1) -> bytes:
    vals = [(((i * 29 + salt * 7) % 113) - 56) / 32.0 for i in range(count)]
    return struct.pack(f"<{count}H", *(f32_to_bf16_u16(v) for v in vals))


def _write_safetensors(path: Path, tensors: list[tuple[str, str, tuple[int, ...], bytes]]) -> None:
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


def _build_mini_vlm_checkpoint(root: Path) -> Path:
    """Create a minimal 2-layer VLM checkpoint passing every architecture & transform gate."""
    root.mkdir(parents=True, exist_ok=True)
    config = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "text_config": {
            "model_type": "qwen3_5_text",
            "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "hidden_size": 64,
            "intermediate_size": 64,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "vocab_size": 8,
            "tie_word_embeddings": False,
        },
        "vision_config": {
            "model_type": "qwen3_5_vision",
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "out_hidden_size": 64,
            "patch_size": 4,
            "temporal_patch_size": 1,
            "spatial_merge_size": 1,
        },
    }
    (root / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    for fname in RUNTIME_FILES:
        if fname == "config.json":
            continue
        (root / fname).write_text("{}", encoding="utf-8")

    tensors: list[tuple[str, str, tuple[int, ...], bytes]] = [
        # Layer 0 (linear_attention)
        ("model.language_model.layers.0.input_layernorm.weight", "BF16", (64,), _bf16_payload(64, 1)),
        ("model.language_model.layers.0.post_attention_layernorm.weight", "BF16", (64,), _bf16_payload(64, 2)),
        ("model.language_model.layers.0.linear_attn.conv1d.weight", "BF16", (8, 1, 4), _bf16_payload(32, 3)),
        ("model.language_model.layers.0.linear_attn.in_proj_qkv.weight", "BF16", (4, 64), _bf16_payload(256, 4)),
        ("model.language_model.layers.0.linear_attn.in_proj_a.weight", "BF16", (4, 64), _bf16_payload(256, 5)),
        ("model.language_model.layers.0.linear_attn.in_proj_b.weight", "BF16", (4, 64), _bf16_payload(256, 6)),
        ("model.language_model.layers.0.linear_attn.out_proj.weight", "BF16", (4, 64), _bf16_payload(256, 7)),
        ("model.language_model.layers.0.mlp.gate_proj.weight", "BF16", (4, 64), _bf16_payload(256, 8)),
        ("model.language_model.layers.0.mlp.down_proj.weight", "BF16", (4, 64), _bf16_payload(256, 9)),
        # Layer 1 (full_attention)
        ("model.language_model.layers.1.input_layernorm.weight", "BF16", (64,), _bf16_payload(64, 10)),
        ("model.language_model.layers.1.post_attention_layernorm.weight", "BF16", (64,), _bf16_payload(64, 11)),
        ("model.language_model.layers.1.self_attn.q_norm.weight", "BF16", (16,), _bf16_payload(16, 12)),
        ("model.language_model.layers.1.self_attn.k_norm.weight", "BF16", (16,), _bf16_payload(16, 13)),
        ("model.language_model.layers.1.self_attn.q_proj.weight", "BF16", (4, 64), _bf16_payload(256, 14)),
        ("model.language_model.layers.1.mlp.down_proj.weight", "BF16", (4, 64), _bf16_payload(256, 15)),
        # Shared text + vision + excluded mtp
        ("model.language_model.norm.weight", "BF16", (64,), _bf16_payload(64, 16)),
        ("model.language_model.embed_tokens.weight", "BF16", (8, 64), _bf16_payload(512, 17)),
        ("lm_head.weight", "BF16", (8, 64), _bf16_payload(512, 18)),
        ("model.visual.patch_embed.weight", "BF16", (4, 64), _bf16_payload(256, 19)),
        ("mtp.layers.0.fc.weight", "BF16", (4, 64), _bf16_payload(256, 20)),
    ]
    shard_name = "model-00001-of-00001.safetensors"
    _write_safetensors(root / shard_name, tensors)
    weight_map = {name: shard_name for name, _, _, _ in tensors}
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )
    return root


def _build_mini_text_only_checkpoint(root: Path) -> Path:
    """Create a minimal 2-layer text-only Qwen3_5ForCausalLM checkpoint."""
    root.mkdir(parents=True, exist_ok=True)
    config = {
        "architectures": ["Qwen3_5ForCausalLM"],
        "model_type": "qwen3_5_text",
        "num_hidden_layers": 2,
        "layer_types": ["linear_attention", "full_attention"],
        "hidden_size": 64,
        "intermediate_size": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "vocab_size": 8,
        "tie_word_embeddings": False,
    }
    (root / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    for fname in ("generation_config.json", "tokenizer.json", "tokenizer_config.json"):
        (root / fname).write_text("{}", encoding="utf-8")

    tensors: list[tuple[str, str, tuple[int, ...], bytes]] = [
        ("model.layers.0.input_layernorm.weight", "BF16", (64,), _bf16_payload(64, 1)),
        ("model.layers.0.post_attention_layernorm.weight", "BF16", (64,), _bf16_payload(64, 2)),
        ("model.layers.0.linear_attn.conv1d.weight", "BF16", (8, 1, 4), _bf16_payload(32, 3)),
        ("model.layers.0.linear_attn.in_proj_a.weight", "BF16", (4, 64), _bf16_payload(256, 4)),
        ("model.layers.0.mlp.gate_proj.weight", "BF16", (4, 64), _bf16_payload(256, 5)),
        ("model.layers.1.input_layernorm.weight", "BF16", (64,), _bf16_payload(64, 6)),
        ("model.layers.1.post_attention_layernorm.weight", "BF16", (64,), _bf16_payload(64, 7)),
        ("model.layers.1.self_attn.q_norm.weight", "BF16", (16,), _bf16_payload(16, 8)),
        ("model.layers.1.self_attn.k_norm.weight", "BF16", (16,), _bf16_payload(16, 9)),
        ("model.layers.1.self_attn.q_proj.weight", "BF16", (4, 64), _bf16_payload(256, 10)),
        ("model.layers.1.mlp.down_proj.weight", "BF16", (4, 64), _bf16_payload(256, 11)),
        ("model.norm.weight", "BF16", (64,), _bf16_payload(64, 12)),
        ("model.embed_tokens.weight", "BF16", (8, 64), _bf16_payload(512, 13)),
        ("lm_head.weight", "BF16", (8, 64), _bf16_payload(512, 14)),
    ]
    _write_safetensors(root / "model.safetensors", tensors)
    return root


class PresetAndRuleResolutionTest(unittest.TestCase):
    """Preset and `--rule` resolution over the committed 1199-key inventory."""

    @classmethod
    def setUpClass(cls):
        cls.manifest = load_manifest()
        cls.keys = load_keys()
        cls.base = classify_keys(cls.keys, cls.manifest)

    def test_q4_dynamic_promotes_sensitive_layers_and_keeps_vision_preserved(self):
        plan = resolve_precision_plan(
            self.base, self.manifest, preset="q4-dynamic", num_hidden_layers=64
        )
        self.assertEqual(plan.base_bits, 4)
        self.assertEqual(plan.group_size, 64)
        self.assertTrue(plan.is_mixed)

        # 8-bit: embed_tokens, lm_head, 48x in_proj_a, 48x in_proj_b -> 98 modules.
        self.assertEqual(plan.bits_by_key["model.language_model.embed_tokens.weight"], 8)
        self.assertEqual(plan.bits_by_key["lm_head.weight"], 8)
        self.assertEqual(
            plan.bits_by_key["model.language_model.layers.0.linear_attn.in_proj_a.weight"], 8
        )
        self.assertEqual(
            plan.bits_by_key["model.language_model.layers.0.linear_attn.in_proj_b.weight"], 8
        )

        # 6-bit: self_attn.*_proj (64), layer 0 mlp (3), layer 63 mlp (3), out_proj (48) -> 118.
        self.assertEqual(
            plan.bits_by_key["model.language_model.layers.3.self_attn.q_proj.weight"], 6
        )
        self.assertEqual(
            plan.bits_by_key["model.language_model.layers.0.mlp.gate_proj.weight"], 6
        )
        self.assertEqual(
            plan.bits_by_key["model.language_model.layers.63.mlp.down_proj.weight"], 6
        )
        self.assertEqual(
            plan.bits_by_key["model.language_model.layers.0.linear_attn.out_proj.weight"], 6
        )

        # Interior MLP and qkv/z stay 4-bit.
        self.assertEqual(
            plan.bits_by_key["model.language_model.layers.10.mlp.gate_proj.weight"], 4
        )
        self.assertEqual(
            plan.bits_by_key["model.language_model.layers.0.linear_attn.in_proj_qkv.weight"], 4
        )

        counts = {
            b: sum(1 for v in plan.bits_by_key.values() if v == b)
            for b in (4, 6, 8)
        }
        self.assertEqual(counts, {8: 98, 6: 118, 4: 282})
        self.assertEqual(len(plan.overrides), 98 + 118)
        # Vision stays preserved, mtp stays excluded.
        self.assertEqual(len(plan.classification.preserved), 686)
        self.assertEqual(len(plan.classification.excluded), 15)

    def test_q5_q6_q8_dynamic_presets_form_monotonic_mixed_precision_ladder(self):
        # q5-dynamic: 8-bit boundary/gates/self_attn (162), 6-bit out_proj + first/last MLP (54), 5-bit interior (282).
        p5 = resolve_precision_plan(
            self.base, self.manifest, preset="q5-dynamic", num_hidden_layers=64
        )
        self.assertEqual(p5.base_bits, 5)
        self.assertTrue(p5.is_mixed)
        self.assertEqual(p5.bits_by_key["model.language_model.layers.3.self_attn.q_proj.weight"], 8)
        self.assertEqual(p5.bits_by_key["model.language_model.layers.0.linear_attn.out_proj.weight"], 6)
        self.assertEqual(p5.bits_by_key["model.language_model.layers.10.mlp.gate_proj.weight"], 5)
        self.assertEqual(
            {b: sum(1 for v in p5.bits_by_key.values() if v == b) for b in (5, 6, 8)},
            {8: 162, 6: 54, 5: 282},
        )
        self.assertEqual(len(p5.overrides), 162 + 54)

        # q6-dynamic: 8-bit boundary/gates/self_attn/out_proj/first+last MLP (216), 6-bit interior (282).
        p6 = resolve_precision_plan(
            self.base, self.manifest, preset="q6-dynamic", num_hidden_layers=64
        )
        self.assertEqual(p6.base_bits, 6)
        self.assertTrue(p6.is_mixed)
        self.assertEqual(p6.bits_by_key["model.language_model.layers.0.linear_attn.out_proj.weight"], 8)
        self.assertEqual(p6.bits_by_key["model.language_model.layers.10.mlp.gate_proj.weight"], 6)
        self.assertEqual(
            {b: sum(1 for v in p6.bits_by_key.values() if v == b) for b in (6, 8)},
            {8: 216, 6: 282},
        )
        self.assertEqual(len(p6.overrides), 216)

        # q8-dynamic: unquantized BF16 boundary & GDN gates (98), Q8G64 all other linears (400).
        p8 = resolve_precision_plan(
            self.base, self.manifest, preset="q8-dynamic", num_hidden_layers=64
        )
        self.assertEqual(p8.base_bits, 8)
        self.assertTrue(p8.is_mixed)
        self.assertNotIn("lm_head.weight", p8.bits_by_key)
        self.assertNotIn("model.language_model.embed_tokens.weight", p8.bits_by_key)
        self.assertIs(p8.overrides["lm_head"], False)
        self.assertIs(p8.overrides["model.language_model.embed_tokens"], False)
        self.assertIs(
            p8.overrides["model.language_model.layers.0.linear_attn.in_proj_a"], False
        )
        self.assertEqual(len(p8.bits_by_key), 400)
        self.assertTrue(all(v == 8 for v in p8.bits_by_key.values()))
        self.assertEqual(len(p8.overrides), 98)
        self.assertEqual(len(p8.classification.preserved), 686 + 98)
        self.assertEqual(len(p8.classification.excluded), 15)

    def test_uniform_presets_emit_no_overrides(self):
        for preset, expected_bits in (("q4", 4), ("q5", 5), ("q6", 6), ("q8", 8)):
            with self.subTest(preset=preset):
                plan = resolve_precision_plan(
                    self.base, self.manifest, preset=preset, num_hidden_layers=64
                )
                self.assertEqual(plan.base_bits, expected_bits)
                self.assertFalse(plan.is_mixed)
                self.assertEqual(plan.overrides, {})
                self.assertTrue(
                    all(v == expected_bits for v in plan.bits_by_key.values())
                )

    def test_rules_override_presets_and_support_bf16_demotion(self):
        plan = resolve_precision_plan(
            self.base,
            self.manifest,
            preset="q4-dynamic",
            rules=(
                "lm_head.weight:bf16",
                "*down_proj.weight:5",
                "model.language_model.layers.10.mlp.down_proj.weight:8",
            ),
            num_hidden_layers=64,
        )
        self.assertNotIn("lm_head.weight", plan.bits_by_key)
        self.assertIn("lm_head.weight", plan.classification.preserved)
        self.assertIs(plan.overrides["lm_head"], False)
        self.assertEqual(
            plan.bits_by_key["model.language_model.layers.10.mlp.down_proj.weight"], 8
        )
        self.assertEqual(
            plan.bits_by_key["model.language_model.layers.11.mlp.down_proj.weight"], 5
        )

    def test_refuses_bad_rules_and_group_sizes(self):
        self.assertEqual(parse_rule("lm_head.weight:5").bits, 5)
        with self.assertRaises(ManifestError):
            parse_rule("no_colon")
        with self.assertRaises(ManifestError):
            parse_rule("lm_head.weight:3")
        with self.assertRaises(ManifestError):
            resolve_precision_plan(
                self.base, self.manifest, rules=("model.visual.*:8",)
            )
        with self.assertRaises(ManifestError):
            resolve_precision_plan(self.base, self.manifest, group_size=32)


class EndToEndMixedPrecisionConversionTest(unittest.TestCase):
    """End-to-end conversion, MLX config.json + index.json, and validator gates."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.source = _build_mini_vlm_checkpoint(self.tmp / "src_vlm")

    def test_q4_dynamic_with_bf16_rule_validates_and_writes_mlx_config(self):
        out = self.tmp / "out_mixed"
        summary = convert_model(
            self.source,
            out,
            preset="q4-dynamic",
            rules=("model.language_model.layers.1.mlp.down_proj.weight:bf16",),
            quantize_backend="stdlib",
        )
        self.assertEqual(
            summary["shards"][0]["output"],
            "model-00001-of-00001-mixed-g64.safetensors",
        )

        # Validator accepts the valid mixed-precision artifact with zero findings.
        findings = validate_output(out)
        self.assertEqual(findings, (), f"unexpected findings: {findings}")

        index = json.loads((out / "index.json").read_text(encoding="utf-8"))
        cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))

        q_meta = index["metadata"]["quantization"]
        self.assertEqual(q_meta["mode"], "affine")
        self.assertEqual(q_meta["bits"], 4)
        self.assertEqual(q_meta["group_size"], 64)
        self.assertEqual(q_meta["overrides"]["lm_head"], {"bits": 8, "group_size": 64})
        self.assertEqual(
            q_meta["overrides"]["model.language_model.embed_tokens"],
            {"bits": 8, "group_size": 64},
        )
        self.assertEqual(
            q_meta["overrides"]["model.language_model.layers.1.self_attn.q_proj"],
            {"bits": 6, "group_size": 64},
        )
        self.assertIs(
            q_meta["overrides"]["model.language_model.layers.1.mlp.down_proj"],
            False,
        )

        # MLX config.json quantization block matches index.json overrides.
        cfg_q = cfg["quantization"]
        self.assertEqual(cfg_q["mode"], "affine")
        self.assertEqual(cfg_q["bits"], 4)
        self.assertEqual(cfg_q["group_size"], 64)
        self.assertEqual(cfg_q["lm_head"], {"bits": 8, "group_size": 64})
        self.assertIs(cfg_q["model.language_model.layers.1.mlp.down_proj"], False)

        # Verify actual packed tensor shapes on disk for Q4, Q6, Q8, and BF16!
        shard_path = out / "model-00001-of-00001-mixed-g64.safetensors"
        header = read_header(shard_path)
        # Q4: [4, 64] -> [4, 8]
        self.assertEqual(
            header.entry("model.language_model.layers.0.linear_attn.in_proj_qkv.weight").shape,
            (4, 8),
        )
        # Q6: [4, 64] -> [4, 12]
        self.assertEqual(
            header.entry("model.language_model.layers.1.self_attn.q_proj.weight").shape,
            (4, 12),
        )
        # Q8: [8, 64] -> [8, 16]
        self.assertEqual(header.entry("lm_head.weight").shape, (8, 16))
        # BF16 override: [4, 64] preserved as BF16 with no scales/biases
        bf16_entry = header.entry("model.language_model.layers.1.mlp.down_proj.weight")
        self.assertEqual(bf16_entry.dtype, "BF16")
        self.assertEqual(bf16_entry.shape, (4, 64))
        self.assertNotIn(
            "model.language_model.layers.1.mlp.down_proj.scales",
            index["weight_map"],
        )

    def test_q5_q6_q8_dynamic_end_to_end_validate(self):
        for preset in ("q5-dynamic", "q6-dynamic", "q8-dynamic"):
            with self.subTest(preset=preset):
                out = self.tmp / f"out_{preset}"
                summary = convert_model(
                    self.source,
                    out,
                    preset=preset,
                    quantize_backend="stdlib",
                )
                self.assertEqual(
                    summary["shards"][0]["output"],
                    "model-00001-of-00001-mixed-g64.safetensors",
                )
                findings = validate_output(out)
                self.assertEqual(findings, (), f"{preset}: {findings}")

    def test_uniform_q5_q6_and_q8_use_expected_shard_suffix_and_validate(self):
        for preset, expected_suffix, expected_cols in (
            ("q5", "model-00001-of-00001-q5g64.safetensors", 10),
            ("q6", "model-00001-of-00001-q6g64.safetensors", 12),
            ("q8", "model-00001-of-00001-q8g64.safetensors", 16),
        ):
            with self.subTest(preset=preset):
                out = self.tmp / f"out_{preset}"
                summary = convert_model(
                    self.source, out, preset=preset, quantize_backend="stdlib"
                )
                self.assertEqual(summary["shards"][0]["output"], expected_suffix)
                self.assertEqual(validate_output(out), ())
                index = json.loads((out / "index.json").read_text(encoding="utf-8"))
                self.assertNotIn("overrides", index["metadata"]["quantization"])
                header = read_header(out / expected_suffix)
                self.assertEqual(header.entry("lm_head.weight").shape, (8, expected_cols))

    def test_q5_rule_override_converts_and_validates(self):
        out = self.tmp / "out_q5_rule"
        summary = convert_model(
            self.source,
            out,
            preset="q4",
            rules=("*mlp.*_proj.weight:5",),
            quantize_backend="stdlib",
        )
        self.assertEqual(
            summary["shards"][0]["output"],
            "model-00001-of-00001-mixed-g64.safetensors",
        )
        self.assertEqual(validate_output(out), ())
        index = json.loads((out / "index.json").read_text(encoding="utf-8"))
        self.assertEqual(
            index["metadata"]["quantization"]["overrides"][
                "model.language_model.layers.0.mlp.gate_proj"
            ],
            {"bits": 5, "group_size": 64},
        )
        header = read_header(out / "model-00001-of-00001-mixed-g64.safetensors")
        self.assertEqual(
            header.entry("model.language_model.layers.0.mlp.gate_proj.weight").shape,
            (4, 10),
        )

    def test_validator_rejects_malformed_q6_q8_shape_and_config_mismatch(self):
        out = self.tmp / "out_bad_shape"
        convert_model(
            self.source, out, preset="q4-dynamic", quantize_backend="stdlib"
        )
        self.assertEqual(validate_output(out), ())

        # Tamper index.json to claim lm_head (which has Q8 shape [8, 16]) is 6-bit.
        index_path = out / "index.json"
        index = json.loads(index_path.read_text(encoding="utf-8"))
        index["metadata"]["quantization"]["overrides"]["lm_head"]["bits"] = 6
        index_path.write_text(json.dumps(index, indent=2), encoding="utf-8")

        findings = validate_output(out)
        details = [f.detail for f in findings]
        self.assertTrue(
            any("packed weight shape" in d and "6-bit" in d for d in details),
            f"expected shape mismatch finding, got: {findings}",
        )
        self.assertTrue(
            any("per-module overrides disagree" in d for d in details),
            f"expected config mismatch finding, got: {findings}",
        )

    def test_text_only_qwen3_5_causal_lm_checkpoint_converts_and_validates(self):
        src_text = _build_mini_text_only_checkpoint(self.tmp / "src_text")
        out_text = self.tmp / "out_text"
        cfg = load_config(src_text / "config.json")
        self.assertEqual(cfg["architectures"], ["Qwen3_5ForCausalLM"])

        convert_model(
            src_text, out_text, preset="q4-dynamic", quantize_backend="stdlib"
        )
        self.assertEqual(validate_output(out_text), ())
        profile = json.loads((out_text / "profile.json").read_text(encoding="utf-8"))
        self.assertEqual(profile["architecture"], "Qwen3_5ForCausalLM")
        self.assertNotIn("vision_config", profile)

    def test_unrelated_causal_lm_architecture_still_refused(self):
        bad_cfg = self.tmp / "bad_config.json"
        bad_cfg.write_text(
            json.dumps(
                {
                    "architectures": ["LlamaForCausalLM"],
                    "model_type": "llama",
                    "num_hidden_layers": 2,
                    "hidden_size": 64,
                    "intermediate_size": 128,
                    "vocab_size": 32,
                    "layer_types": ["full_attention", "full_attention"],
                }
            ),
            encoding="utf-8",
        )
        with self.assertRaises(ConfigError) as caught:
            load_config(bad_cfg)
        self.assertIn("LlamaForCausalLM", str(caught.exception))

    def test_cli_parses_all_new_flags_and_rejects_bad_group_size(self):
        parser = build_parser()
        parsed = parser.parse_args(
            [
                "convert",
                "--source",
                "org/model",
                "--out",
                "out_dir",
                "--preset",
                "q4-dynamic",
                "--bits",
                "4",
                "--group-size",
                "64",
                "--rule",
                "lm_head.weight:8",
                "--rule",
                "*down_proj.weight:6",
                "--method",
                "awq",
                "--calibration-data",
                "bartowski-v3",
                "--calibration-samples",
                "64",
                "--calibration-seq-len",
                "512",
                "--calibration-cache-dir",
                "cache_dir",
                "--speculator",
                "org/drafter",
            ]
        )
        self.assertEqual(parsed.preset, "q4-dynamic")
        self.assertEqual(parsed.rule, ["lm_head.weight:8", "*down_proj.weight:6"])
        self.assertEqual(parsed.method, "awq")
        self.assertEqual(parsed.calibration_data, "bartowski-v3")
        self.assertEqual(parsed.speculator, "org/drafter")
        self.assertFalse(parsed.hadamard)

        parsed_q5_had = parser.parse_args(
            [
                "convert",
                "--source",
                "org/model",
                "--out",
                "out_dir",
                "--preset",
                "q5",
                "--rule",
                "lm_head.weight:5",
                "--hadamard",
            ]
        )
        self.assertEqual(parsed_q5_had.preset, "q5")
        self.assertEqual(parsed_q5_had.rule, ["lm_head.weight:5"])
        self.assertTrue(parsed_q5_had.hadamard)

        # Invalid group size must exit non-zero via CLI and write nothing.
        bad_out = self.tmp / "out_bad_gs"
        code = main(
            [
                "convert",
                "--source",
                str(self.source),
                "--out",
                str(bad_out),
                "--group-size",
                "32",
            ]
        )
        self.assertEqual(code, 1)
        self.assertFalse(bad_out.exists())

    def test_hf_repo_source_lazily_calls_snapshot_download(self):
        fake_hub = mock.MagicMock()
        fake_hub.snapshot_download.return_value = str(self.source)
        out = self.tmp / "out_hf"

        real_import = __import__("importlib").import_module

        def _fake_import(name):
            if name == "huggingface_hub":
                return fake_hub
            return real_import(name)

        with (
            mock.patch.dict(
                __import__("os").environ,
                {"HF_TOKEN": "", "HUGGING_FACE_HUB_TOKEN": ""},
                clear=False,
            ),
            mock.patch("convert.convert.drive.importlib.import_module", side_effect=_fake_import),
        ):
            convert_model(
                "nerkyor/Qwen3.8-27B-Test",
                out,
                preset="q4",
                quantize_backend="stdlib",
            )
        fake_hub.snapshot_download.assert_any_call(
            repo_id="nerkyor/Qwen3.8-27B-Test"
        )
        self.assertEqual(validate_output(out), ())

    def test_preserve_sensitive_matrix_across_all_adapters_and_precedence(self):
        from convert.convert.drive import DriveError
        from convert.convert.manifest import (
            INKLING2_MANIFEST_PATH,
            MINICPM5_MANIFEST_PATH,
            PRESERVE_SENSITIVE_TIERS,
            QWEN4_MANIFEST_PATH,
        )

        self.assertEqual(
            PRESERVE_SENSITIVE_TIERS, ("gates", "sensitive", "trunk", "non-expert")
        )

        # CLI parser accepts --preserve-sensitive.
        parser = build_parser()
        parsed = parser.parse_args(
            [
                "convert",
                "--source",
                "org/model",
                "--out",
                "out_dir",
                "--preset",
                "q4-dynamic",
                "--preserve-sensitive",
                "gates",
            ]
        )
        self.assertEqual(parsed.preserve_sensitive, "gates")

        # 1. qwen3_5 (dense): gates, sensitive, trunk work; non-expert MUST be refused.
        q35_manifest = load_manifest()
        q35_keys = load_keys()
        q35_base = classify_keys(q35_keys, q35_manifest)

        # Default preset unchanged when preserve_sensitive is omitted.
        q35_default = resolve_precision_plan(
            q35_base, q35_manifest, preset="q4-dynamic", num_hidden_layers=64
        )
        self.assertEqual(
            q35_default.bits_by_key["model.language_model.embed_tokens.weight"], 8
        )
        self.assertEqual(q35_default.bits_by_key["lm_head.weight"], 8)

        q35_gates = resolve_precision_plan(
            q35_base,
            q35_manifest,
            preset="q4-dynamic",
            preserve_sensitive="gates",
            num_hidden_layers=64,
        )
        self.assertIs(q35_gates.overrides["model.language_model.embed_tokens"], False)
        self.assertIs(
            q35_gates.overrides["model.language_model.layers.0.linear_attn.in_proj_a"],
            False,
        )
        self.assertIs(
            q35_gates.overrides["model.language_model.layers.0.linear_attn.in_proj_b"],
            False,
        )
        self.assertEqual(q35_gates.bits_by_key["lm_head.weight"], 8)

        q35_sensitive = resolve_precision_plan(
            q35_base,
            q35_manifest,
            preset="q4-dynamic",
            preserve_sensitive="sensitive",
            num_hidden_layers=64,
        )
        self.assertIs(q35_sensitive.overrides["lm_head"], False)
        self.assertEqual(
            q35_sensitive.bits_by_key["model.language_model.layers.3.self_attn.q_proj.weight"],
            6,
        )

        q35_trunk = resolve_precision_plan(
            q35_base,
            q35_manifest,
            preset="q4-dynamic",
            preserve_sensitive="trunk",
            num_hidden_layers=64,
        )
        self.assertIs(
            q35_trunk.overrides["model.language_model.layers.3.self_attn.q_proj"], False
        )
        self.assertIs(
            q35_trunk.overrides["model.language_model.layers.0.linear_attn.in_proj_qkv"],
            False,
        )
        # Interior dense MLP stays quantized.
        self.assertEqual(
            q35_trunk.bits_by_key["model.language_model.layers.1.mlp.gate_proj.weight"], 4
        )

        # Dense qwen3_5 refuses non-expert in resolve_precision_plan, convert_model, and CLI.
        with self.assertRaises(ManifestError):
            resolve_precision_plan(
                q35_base,
                q35_manifest,
                preset="q4-dynamic",
                preserve_sensitive="non-expert",
                num_hidden_layers=64,
            )
        refused_out = self.tmp / "out_q35_non_expert"
        with self.assertRaises(DriveError):
            convert_model(
                self.source,
                refused_out,
                preset="q4-dynamic",
                preserve_sensitive="non-expert",
                quantize_backend="stdlib",
            )
        self.assertFalse(refused_out.exists())
        cli_refused = self.tmp / "out_q35_cli_refused"
        code = main(
            [
                "convert",
                "--source",
                str(self.source),
                "--out",
                str(cli_refused),
                "--preset",
                "q4-dynamic",
                "--preserve-sensitive",
                "non-expert",
            ]
        )
        self.assertEqual(code, 1)
        self.assertFalse(cli_refused.exists())

        # Precedence: preset < --preserve-sensitive < --rule.
        q35_prec = resolve_precision_plan(
            q35_base,
            q35_manifest,
            preset="q4-dynamic",
            preserve_sensitive="gates",
            rules=("model.language_model.embed_tokens.weight:8",),
            num_hidden_layers=64,
        )
        self.assertEqual(
            q35_prec.bits_by_key["model.language_model.embed_tokens.weight"], 8
        )
        self.assertIs(
            q35_prec.overrides["model.language_model.layers.0.linear_attn.in_proj_a"],
            False,
        )

        # 2. inkling2 across all 4 tiers.
        ink_manifest = load_manifest(INKLING2_MANIFEST_PATH)
        ink_keys = (
            "model.llm.embed.weight",
            "model.llm.unembed.weight",
            "model.llm.layers.0.attn.wq_du.weight",
            "model.llm.layers.0.attn.gate_attn.weight",
            "model.llm.layers.0.mlp.experts.w13_weight",
            "model.llm.layers.0.mlp.experts.w2_weight",
        )
        ink_base = classify_keys(ink_keys, ink_manifest)
        for tier, expect_bf16 in (
            ("gates", {"model.llm.embed", "model.llm.layers.0.attn.gate_attn"}),
            (
                "sensitive",
                {
                    "model.llm.embed",
                    "model.llm.unembed",
                    "model.llm.layers.0.attn.gate_attn",
                },
            ),
            (
                "trunk",
                {
                    "model.llm.embed",
                    "model.llm.layers.0.attn.wq_du",
                    "model.llm.layers.0.attn.gate_attn",
                },
            ),
            (
                "non-expert",
                {
                    "model.llm.embed",
                    "model.llm.unembed",
                    "model.llm.layers.0.attn.wq_du",
                    "model.llm.layers.0.attn.gate_attn",
                },
            ),
        ):
            with self.subTest(adapter="inkling2", tier=tier):
                plan = resolve_precision_plan(
                    ink_base, ink_manifest, preset="q4-dynamic", preserve_sensitive=tier
                )
                bf16_mods = {k for k, v in plan.overrides.items() if v is False}
                self.assertEqual(bf16_mods, expect_bf16)
                self.assertEqual(
                    plan.bits_by_key["model.llm.layers.0.mlp.experts.w13_weight"], 4
                )

        # 3. minicpm5 across all 4 tiers (uniform q4 base so embed/lm_head changes are visible).
        mc_manifest = load_manifest(MINICPM5_MANIFEST_PATH)
        mc_keys = (
            "model.embed_tokens.weight",
            "lm_head.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.mlp.gate_proj.weight",
            "model.layers.1.mlp.shared_experts.gate_proj.weight",
            "model.layers.1.mlp.switch_mlp.gate_proj.weight",
        )
        mc_base = classify_keys(mc_keys, mc_manifest)
        for tier, expect_bf16 in (
            ("gates", {"model.embed_tokens"}),
            ("sensitive", {"model.embed_tokens", "lm_head"}),
            (
                "trunk",
                {
                    "model.embed_tokens",
                    "model.layers.0.self_attn.q_proj",
                    "model.layers.0.mlp.gate_proj",
                    "model.layers.1.mlp.shared_experts.gate_proj",
                },
            ),
            (
                "non-expert",
                {
                    "model.embed_tokens",
                    "lm_head",
                    "model.layers.0.self_attn.q_proj",
                    "model.layers.0.mlp.gate_proj",
                    "model.layers.1.mlp.shared_experts.gate_proj",
                },
            ),
        ):
            with self.subTest(adapter="minicpm5", tier=tier):
                plan = resolve_precision_plan(
                    mc_base, mc_manifest, preset="q4", preserve_sensitive=tier
                )
                bf16_mods = {k for k, v in plan.overrides.items() if v is False}
                self.assertEqual(bf16_mods, expect_bf16)
                self.assertEqual(
                    plan.bits_by_key["model.layers.1.mlp.switch_mlp.gate_proj.weight"],
                    4,
                )

        # 4. qwen4 manifest-level check across all 4 tiers + --rule override.
        q4_manifest = load_manifest(QWEN4_MANIFEST_PATH)
        q4_keys = (
            "model.embed_tokens.weight",
            "lm_head.weight",
            "model.layers.0.linear_attn.in_proj_a.weight",
            "model.layers.0.linear_attn.in_proj_b.weight",
            "model.layers.0.linear_attn.in_proj_qkv.weight",
            "model.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
            "model.layers.0.mlp.shared_expert_gate.weight",
            "model.layers.0.mlp.shared_expert.gate_proj.weight",
            "model.layers.0.mlp.switch_mlp.gate_proj.weight",
            "model.layers.1.ple.key_proj.weight",
            "model.layers.1.ple.ple_embedding.ngram_embedding.0.weight",
            "model.layers.2.self_attn.q_proj.weight",
            "model.layers.2.self_attn.indexer.index_qk_proj.weight",
        )
        q4_base = classify_keys(q4_keys, q4_manifest)
        q4_ne = resolve_precision_plan(
            q4_base,
            q4_manifest,
            preset="q4-dynamic",
            preserve_sensitive="non-expert",
            rules=("lm_head.weight:8",),
        )
        self.assertEqual(q4_ne.bits_by_key["lm_head.weight"], 8)
        self.assertIs(q4_ne.overrides["model.layers.2.self_attn.q_proj"], False)
        self.assertEqual(
            q4_ne.bits_by_key["model.layers.0.mlp.switch_mlp.gate_proj.weight"], 4
        )
        self.assertEqual(
            q4_ne.bits_by_key["model.layers.1.ple.ple_embedding.ngram_embedding.0.weight"],
            4,
        )


if __name__ == "__main__":
    unittest.main()
