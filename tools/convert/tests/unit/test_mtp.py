"""Unit tests for automatic native MTP retention and `--no-mtp` opt-out."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from convert.cli import build_parser
from convert.convert.drive import RUNTIME_FILES, convert_model
from convert.convert.validate import validate_output

from .test_mixed_precision import _bf16_payload, _write_safetensors


def _build_mini_vlm_with_mtp(root: Path) -> Path:
    """Create a 2-layer Qwen3.5 VLM fixture with a full 15-tensor native MTP head."""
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
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "vocab_size": 8,
            "tie_word_embeddings": False,
            "mtp_num_hidden_layers": 1,
        },
        "vision_config": {
            "model_type": "qwen3_5_vision",
            "depth": 1,
            "hidden_size": 64,
            "intermediate_size": 64,
            "out_hidden_size": 64,
            "patch_size": 16,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
        },
    }
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    for name in RUNTIME_FILES:
        if name != "config.json":
            (root / name).write_text("{}", encoding="utf-8")

    tensors = [
        # Layer 0 (linear_attention)
        ("model.language_model.layers.0.input_layernorm.weight", "BF16", (64,), _bf16_payload(64, 1)),
        ("model.language_model.layers.0.post_attention_layernorm.weight", "BF16", (64,), _bf16_payload(64, 2)),
        ("model.language_model.layers.0.linear_attn.norm.weight", "BF16", (64,), _bf16_payload(64, 3)),
        ("model.language_model.layers.0.linear_attn.A_log", "F32", (4,), b"\x00" * 16),
        ("model.language_model.layers.0.linear_attn.dt_bias", "BF16", (4,), _bf16_payload(4, 4)),
        ("model.language_model.layers.0.linear_attn.conv1d.weight", "BF16", (8, 1, 4), _bf16_payload(32, 5)),
        ("model.language_model.layers.0.linear_attn.in_proj_qkv.weight", "BF16", (4, 64), _bf16_payload(256, 6)),
        ("model.language_model.layers.0.linear_attn.in_proj_a.weight", "BF16", (4, 64), _bf16_payload(256, 7)),
        ("model.language_model.layers.0.linear_attn.in_proj_b.weight", "BF16", (4, 64), _bf16_payload(256, 8)),
        ("model.language_model.layers.0.linear_attn.out_proj.weight", "BF16", (4, 64), _bf16_payload(256, 9)),
        ("model.language_model.layers.0.mlp.gate_proj.weight", "BF16", (4, 64), _bf16_payload(256, 10)),
        # Layer 1 (full_attention)
        ("model.language_model.layers.1.input_layernorm.weight", "BF16", (64,), _bf16_payload(64, 11)),
        ("model.language_model.layers.1.post_attention_layernorm.weight", "BF16", (64,), _bf16_payload(64, 12)),
        ("model.language_model.layers.1.self_attn.q_norm.weight", "BF16", (32,), _bf16_payload(32, 13)),
        ("model.language_model.layers.1.self_attn.k_norm.weight", "BF16", (32,), _bf16_payload(32, 14)),
        ("model.language_model.layers.1.self_attn.q_proj.weight", "BF16", (4, 64), _bf16_payload(256, 15)),
        ("model.language_model.layers.1.mlp.down_proj.weight", "BF16", (4, 64), _bf16_payload(256, 16)),
        # Shared text + vision
        ("model.language_model.norm.weight", "BF16", (64,), _bf16_payload(64, 17)),
        ("model.language_model.embed_tokens.weight", "BF16", (8, 64), _bf16_payload(512, 18)),
        ("lm_head.weight", "BF16", (8, 64), _bf16_payload(512, 19)),
        ("model.visual.patch_embed.weight", "BF16", (4, 64), _bf16_payload(256, 20)),
        # Full 15-tensor native Qwen3.5 MTP head
        ("mtp.fc.weight", "BF16", (64, 128), _bf16_payload(64 * 128, 21)),
        ("mtp.pre_fc_norm_embedding.weight", "BF16", (64,), _bf16_payload(64, 22)),
        ("mtp.pre_fc_norm_hidden.weight", "BF16", (64,), _bf16_payload(64, 23)),
        ("mtp.norm.weight", "BF16", (64,), _bf16_payload(64, 24)),
        ("mtp.layers.0.input_layernorm.weight", "BF16", (64,), _bf16_payload(64, 25)),
        ("mtp.layers.0.post_attention_layernorm.weight", "BF16", (64,), _bf16_payload(64, 26)),
        ("mtp.layers.0.self_attn.q_norm.weight", "BF16", (32,), _bf16_payload(32, 27)),
        ("mtp.layers.0.self_attn.k_norm.weight", "BF16", (32,), _bf16_payload(32, 28)),
        ("mtp.layers.0.self_attn.q_proj.weight", "BF16", (4, 64), _bf16_payload(256, 29)),
        ("mtp.layers.0.self_attn.k_proj.weight", "BF16", (4, 64), _bf16_payload(256, 30)),
        ("mtp.layers.0.self_attn.v_proj.weight", "BF16", (4, 64), _bf16_payload(256, 31)),
        ("mtp.layers.0.self_attn.o_proj.weight", "BF16", (4, 64), _bf16_payload(256, 32)),
        ("mtp.layers.0.mlp.gate_proj.weight", "BF16", (4, 64), _bf16_payload(256, 33)),
        ("mtp.layers.0.mlp.up_proj.weight", "BF16", (4, 64), _bf16_payload(256, 34)),
        ("mtp.layers.0.mlp.down_proj.weight", "BF16", (4, 64), _bf16_payload(256, 35)),
    ]
    shard_name = "model-00001-of-00001.safetensors"
    _write_safetensors(root / shard_name, tensors)
    weight_map = {name: shard_name for name, _, _, _ in tensors}
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}),
        encoding="utf-8",
    )
    return root


def _build_dummy_speculator(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps({"model_type": "dflash2"}), encoding="utf-8")
    _write_safetensors(root / "model.safetensors", [("fc.weight", "BF16", (4, 4), _bf16_payload(16, 1))])
    return root


class MtpConversionTests(unittest.TestCase):
    def test_auto_keeps_and_quantizes_mtp_when_no_drafter_is_bundled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _build_mini_vlm_with_mtp(root / "src")
            out = root / "out_q4_dynamic"

            summary = convert_model(
                src, out, preset="q4-dynamic", quantize_backend="stdlib"
            )
            self.assertEqual(validate_output(out), ())
            self.assertTrue(summary["mtp"]["retained"])
            self.assertEqual(summary["mtp"]["tensor_count"], 15)
            self.assertEqual(summary["excluded_tensors"], 0)

            index = json.loads((out / "index.json").read_text(encoding="utf-8"))
            wm = index["weight_map"]
            # 8 linear MTP weights are quantized (.weight + .scales + .biases)
            for mod in (
                "mtp.fc",
                "mtp.layers.0.self_attn.q_proj",
                "mtp.layers.0.self_attn.k_proj",
                "mtp.layers.0.self_attn.v_proj",
                "mtp.layers.0.self_attn.o_proj",
                "mtp.layers.0.mlp.gate_proj",
                "mtp.layers.0.mlp.up_proj",
                "mtp.layers.0.mlp.down_proj",
            ):
                self.assertIn(f"{mod}.weight", wm)
                self.assertIn(f"{mod}.scales", wm)
                self.assertIn(f"{mod}.biases", wm)

            # 7 MTP norm weights stay verbatim BF16 (no .scales)
            for norm in (
                "mtp.pre_fc_norm_embedding.weight",
                "mtp.pre_fc_norm_hidden.weight",
                "mtp.norm.weight",
                "mtp.layers.0.input_layernorm.weight",
                "mtp.layers.0.post_attention_layernorm.weight",
                "mtp.layers.0.self_attn.q_norm.weight",
                "mtp.layers.0.self_attn.k_norm.weight",
            ):
                self.assertIn(norm, wm)
                self.assertNotIn(norm.replace(".weight", ".scales"), wm)

            # q4-dynamic promotes mtp.fc and mtp.layers.0.self_attn.* to 6-bit,
            # while mtp.layers.0.mlp.* stays at base 4-bit.
            overrides = index["metadata"]["quantization"]["overrides"]
            self.assertEqual(overrides["mtp.fc"]["bits"], 6)
            self.assertEqual(overrides["mtp.layers.0.self_attn.q_proj"]["bits"], 6)
            self.assertNotIn("mtp.layers.0.mlp.gate_proj", overrides)

            profile = json.loads((out / "profile.json").read_text(encoding="utf-8"))
            self.assertTrue(profile["mtp"]["retained"])
            # 2-layer backbone has 7 norm_offset targets + 7 MTP norms = 14.
            norm_tx = next(
                tx for tx in profile["one_time_transforms"] if tx["name"] == "norm_offset"
            )
            self.assertEqual(norm_tx["target_count"], 14)

    def test_auto_drops_mtp_when_speculator_bundled_and_on_no_mtp_opt_out(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _build_mini_vlm_with_mtp(root / "src")
            spec = _build_dummy_speculator(root / "spec")

            # 1. Bundling a DFlash2 speculator automatically strips mtp.*
            out_spec = root / "out_spec"
            summary_spec = convert_model(
                src, out_spec, preset="q4", speculator=spec, quantize_backend="stdlib"
            )
            self.assertEqual(validate_output(out_spec), ())
            self.assertFalse(summary_spec["mtp"]["retained"])
            self.assertIn("drafter", summary_spec["mtp"]["reason"])
            self.assertEqual(summary_spec["excluded_tensors"], 15)
            wm_spec = json.loads((out_spec / "index.json").read_text(encoding="utf-8"))["weight_map"]
            self.assertFalse(any(k.startswith("mtp.") for k in wm_spec))

            # 2. Explicit --no-mtp (keep_mtp=False) strips mtp.* even without a drafter.
            out_no_mtp = root / "out_no_mtp"
            summary_no_mtp = convert_model(
                src, out_no_mtp, preset="q4", keep_mtp=False, quantize_backend="stdlib"
            )
            self.assertEqual(validate_output(out_no_mtp), ())
            self.assertFalse(summary_no_mtp["mtp"]["retained"])
            self.assertIn("--no-mtp", summary_no_mtp["mtp"]["reason"])
            self.assertEqual(summary_no_mtp["excluded_tensors"], 15)

            # 3. Explicit --keep-mtp (keep_mtp=True) retains mtp.* alongside a bundled
            #    speculator so a dual-speculator checkpoint ships both.
            out_dual = root / "out_dual"
            summary_dual = convert_model(
                src,
                out_dual,
                preset="q4",
                speculator=spec,
                keep_mtp=True,
                quantize_backend="stdlib",
            )
            self.assertEqual(validate_output(out_dual), ())
            self.assertTrue(summary_dual["mtp"]["retained"])
            self.assertIn("--keep-mtp", summary_dual["mtp"]["reason"])
            self.assertEqual(summary_dual["excluded_tensors"], 0)
            self.assertTrue((out_dual / "speculator" / "config.json").is_file())
            wm_dual = json.loads((out_dual / "index.json").read_text(encoding="utf-8"))["weight_map"]
            self.assertTrue(any(k.startswith("mtp.") for k in wm_dual))
            profile_dual = json.loads((out_dual / "profile.json").read_text(encoding="utf-8"))
            self.assertTrue(profile_dual["mtp"]["retained"])
            self.assertEqual(profile_dual["speculator"]["path"], "speculator")

    def test_cli_parses_no_mtp_and_keep_mtp_flags(self) -> None:
        parser = build_parser()
        default_args = parser.parse_args(["convert", "--source", "a", "--out", "b"])
        self.assertFalse(default_args.no_mtp)
        self.assertFalse(default_args.keep_mtp)
        opt_out_args = parser.parse_args(["convert", "--source", "a", "--out", "b", "--no-mtp"])
        self.assertTrue(opt_out_args.no_mtp)
        self.assertFalse(opt_out_args.keep_mtp)
        keep_args = parser.parse_args(["convert", "--source", "a", "--out", "b", "--keep-mtp"])
        self.assertFalse(keep_args.no_mtp)
        self.assertTrue(keep_args.keep_mtp)
        with self.assertRaises(SystemExit):
            parser.parse_args(["convert", "--source", "a", "--out", "b", "--no-mtp", "--keep-mtp"])


if __name__ == "__main__":
    unittest.main()
