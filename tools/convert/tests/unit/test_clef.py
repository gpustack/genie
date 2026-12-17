"""Unit tests for Cloudflare/clef-flash conversion, validation, and model card rendering."""

from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path

from convert.cli import main
from convert.convert.drive import DriveError, convert_model
from convert.convert.quantize import f32_to_bf16_u16
from convert.convert.reader import read_header
from convert.convert.upload import (
    _prepare_model_card_for_upload,
    ensure_model_card,
    render_model_card,
)
from convert.convert.validate import (
    SAFETENSORS_INDEX_NAME,
    validate_output,
)

from .test_mixed_precision import _build_mini_vlm_checkpoint


def _expected_joint_head_specs(
    *,
    hidden_size: int,
    width: int,
    routing_layers: int,
    layers: int,
    feedforward: int,
) -> list[tuple[str, tuple[int, ...]]]:
    """Return `(name, shape)` for every tensor in `JointSchemaHead`."""
    specs: list[tuple[str, tuple[int, ...]]] = [
        ("hidden_norm.weight", (hidden_size,)),
        ("hidden_norm.bias", (hidden_size,)),
        ("memory_projection.weight", (width, hidden_size)),
        ("question_projection.weight", (width, hidden_size)),
        ("option_question_projection.weight", (width, hidden_size)),
        ("global_projection.weight", (width, hidden_size)),
        ("option_context_projection.weight", (width, hidden_size)),
        ("option_lexical_projection.weight", (width, hidden_size)),
        ("type_embedding.weight", (3, width)),
        ("option_summary_norm.weight", (width,)),
        ("option_summary_norm.bias", (width,)),
        ("field_norm.weight", (width,)),
        ("field_norm.bias", (width,)),
        ("option_norm.weight", (width,)),
        ("option_norm.bias", (width,)),
        ("residual_scorer.0.weight", (width, width * 4)),
        ("residual_scorer.0.bias", (width,)),
        ("residual_scorer.3.weight", (1, width)),
        ("residual_scorer.3.bias", (1,)),
        ("prior_logit_scale", ()),
        ("joint_logit_scale", ()),
        ("residual_gate", ()),
    ]
    for idx in range(routing_layers):
        prefix = f"evidence_layers.{idx}"
        specs.extend(
            [
                (f"{prefix}.query_norm.weight", (width,)),
                (f"{prefix}.query_norm.bias", (width,)),
                (f"{prefix}.memory_norm.weight", (width,)),
                (f"{prefix}.memory_norm.bias", (width,)),
                (f"{prefix}.attention.in_proj_weight", (3 * width, width)),
                (f"{prefix}.attention.in_proj_bias", (3 * width,)),
                (f"{prefix}.attention.out_proj.weight", (width, width)),
                (f"{prefix}.attention.out_proj.bias", (width,)),
                (f"{prefix}.feedforward_norm.weight", (width,)),
                (f"{prefix}.feedforward_norm.bias", (width,)),
                (f"{prefix}.feedforward.0.weight", (feedforward, width)),
                (f"{prefix}.feedforward.0.bias", (feedforward,)),
                (f"{prefix}.feedforward.3.weight", (width, feedforward)),
                (f"{prefix}.feedforward.3.bias", (width,)),
            ]
        )
    for idx in range(layers):
        prefix = f"layers.{idx}"
        specs.extend(
            [
                (f"{prefix}.self_attn.in_proj_weight", (3 * width, width)),
                (f"{prefix}.self_attn.in_proj_bias", (3 * width,)),
                (f"{prefix}.self_attn.out_proj.weight", (width, width)),
                (f"{prefix}.self_attn.out_proj.bias", (width,)),
                (f"{prefix}.multihead_attn.in_proj_weight", (3 * width, width)),
                (f"{prefix}.multihead_attn.in_proj_bias", (3 * width,)),
                (f"{prefix}.multihead_attn.out_proj.weight", (width, width)),
                (f"{prefix}.multihead_attn.out_proj.bias", (width,)),
                (f"{prefix}.linear1.weight", (feedforward, width)),
                (f"{prefix}.linear1.bias", (feedforward,)),
                (f"{prefix}.linear2.weight", (width, feedforward)),
                (f"{prefix}.linear2.bias", (width,)),
                (f"{prefix}.norm1.weight", (width,)),
                (f"{prefix}.norm1.bias", (width,)),
                (f"{prefix}.norm2.weight", (width,)),
                (f"{prefix}.norm2.bias", (width,)),
                (f"{prefix}.norm3.weight", (width,)),
                (f"{prefix}.norm3.bias", (width,)),
            ]
        )
    return specs


def _write_joint_head_safetensors(
    path: Path,
    specs: list[tuple[str, str, tuple[int, ...]]],
    *,
    unalign_header_to_8: bool = True,
) -> None:
    """Write a deterministic safetensors file for `JointSchemaHead`."""
    header: dict = {}
    body = bytearray()
    offset = 0
    for idx, (name, dtype, shape) in enumerate(sorted(specs, key=lambda x: x[0])):
        numel = 1
        for dim in shape:
            numel *= dim
        item_bytes = 4 if dtype in ("F32", "U32", "I32") else 2
        payload = struct.pack(
            f"<{numel}H",
            *(f32_to_bf16_u16(((i + idx) % 17 - 8) / 16.0) for i in range(numel)),
        )
        if item_bytes == 4:
            payload = b"\x00\x00" * numel + payload
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(payload)],
        }
        offset += len(payload)
        body.extend(payload)
    blob = json.dumps(header, separators=(",", ":")).encode("utf-8")
    if unalign_header_to_8:
        # Force data_start % 16 == 8 like upstream Cloudflare/clef-flash.
        pad = (8 - (8 + len(blob)) % 16) % 16
        blob += b" " * pad
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + bytes(body))


def _build_mini_clef_checkpoint(
    root: Path,
    *,
    routing_layers: int = 2,
    layers: int = 4,
    width: int = 16,
    heads: int = 4,
    feedforward: int = 32,
    include_joint_schema_model: bool = True,
    include_readme: bool = True,
) -> Path:
    """Build a synthetic Clef-Flash-like checkpoint matching HF layout."""
    _build_mini_vlm_checkpoint(root)
    # Remove generative-only / legacy VLM companion files absent in Cloudflare/clef-flash.
    for absent_name in (
        "preprocessor_config.json",
        "video_preprocessor_config.json",
        "chat_template.jinja",
        "generation_config.json",
    ):
        (root / absent_name).unlink()

    (root / "processor_config.json").write_text(
        json.dumps(
            {
                "processor_class": "Qwen3VLProcessor",
                "image_processor": {"image_processor_type": "Qwen2VLImageProcessor"},
                "video_processor": {"video_processor_type": "Qwen3VLVideoProcessor"},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (root / "vocab.json").write_text('{"a": 0}\n', encoding="utf-8")
    (root / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")

    hidden_size = 64  # matches _build_mini_vlm_checkpoint text_config.hidden_size
    jh_cfg = {
        "hidden_size": hidden_size,
        "width": width,
        "routing_layers": routing_layers,
        "layers": layers,
        "heads": heads,
        "feedforward": feedforward,
    }
    (root / "joint_head_config.json").write_text(
        json.dumps(jh_cfg, indent=2), encoding="utf-8"
    )
    specs = [
        (name, "BF16", shape)
        for name, shape in _expected_joint_head_specs(
            hidden_size=hidden_size,
            width=width,
            routing_layers=routing_layers,
            layers=layers,
            feedforward=feedforward,
        )
    ]
    _write_joint_head_safetensors(root / "joint_head.safetensors", specs)
    if include_joint_schema_model:
        (root / "joint_schema_model.py").write_text(
            '"""Reference JointSchemaHead module."""\n', encoding="utf-8"
        )
    if include_readme:
        (root / "README.md").write_text(
            "---\nlicense: apache-2.0\nbase_model: Qwen/Qwen3.5-9B\n---\n\n# Clef-Flash\n",
            encoding="utf-8",
        )
    return root


class ClefConversionTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def test_clef_checkpoint_converts_with_processor_config_and_verbatim_joint_head(self):
        src = _build_mini_clef_checkpoint(
            self.tmp / "src_clef", routing_layers=2, layers=4
        )
        out = self.tmp / "out_clef"
        summary = convert_model(
            src,
            out,
            preset="q5-dynamic",
            source_repo="Cloudflare/clef-flash",
            quantize_backend="stdlib",
        )

        # Validation passes with zero findings.
        self.assertEqual(validate_output(out), ())

        # processor_config.json copied; absent chat_template/generation_config/preprocessor_config not created.
        self.assertTrue((out / "processor_config.json").is_file())
        self.assertFalse((out / "preprocessor_config.json").exists())
        self.assertFalse((out / "video_preprocessor_config.json").exists())
        self.assertFalse((out / "chat_template.jinja").exists())
        self.assertFalse((out / "generation_config.json").exists())
        self.assertTrue((out / "joint_schema_model.py").is_file())
        self.assertTrue((out / "joint_head_config.json").is_file())

        # joint_head.safetensors copied byte-for-byte verbatim (never quantized).
        src_jh_bytes = (src / "joint_head.safetensors").read_bytes()
        out_jh_bytes = (out / "joint_head.safetensors").read_bytes()
        self.assertEqual(src_jh_bytes, out_jh_bytes)
        jh_hdr = read_header(out / "joint_head.safetensors")
        self.assertEqual(len(jh_hdr.entries), 122)
        self.assertTrue(all(e.dtype == "BF16" for e in jh_hdr.entries))

        # joint_head tensors are NOT in index.json or model.safetensors.index.json weight_map,
        # and total_size reflects backbone shards only.
        idx = json.loads((out / "index.json").read_text(encoding="utf-8"))
        st_idx = json.loads((out / SAFETENSORS_INDEX_NAME).read_text(encoding="utf-8"))
        for key in idx["weight_map"]:
            self.assertNotIn("evidence_layers", key)
            self.assertNotIn("residual_scorer", key)
            self.assertNotIn("joint_logit_scale", key)
        self.assertEqual(idx["weight_map"], st_idx["weight_map"])
        self.assertEqual(st_idx["metadata"]["total_size"], summary["total_size"])

    def test_clef_conversion_without_optional_joint_schema_model_py_succeeds(self):
        src = _build_mini_clef_checkpoint(
            self.tmp / "src_no_py",
            routing_layers=1,
            layers=2,
            include_joint_schema_model=False,
        )
        out = self.tmp / "out_no_py"
        convert_model(src, out, preset="q4-dynamic", quantize_backend="stdlib")
        self.assertEqual(validate_output(out), ())
        self.assertFalse((out / "joint_schema_model.py").exists())
        self.assertEqual(len(read_header(out / "joint_head.safetensors").entries), 72)

    def test_clef_conversion_with_both_processor_and_preprocessor_preserves_both(self):
        src = _build_mini_clef_checkpoint(
            self.tmp / "src_both_proc", routing_layers=1, layers=2
        )
        (src / "preprocessor_config.json").write_text(
            '{"image_processor_type": "Qwen2VLImageProcessor"}\n', encoding="utf-8"
        )
        out = self.tmp / "out_both_proc"
        convert_model(src, out, preset="q4", quantize_backend="stdlib")
        self.assertEqual(validate_output(out), ())
        self.assertTrue((out / "processor_config.json").is_file())
        self.assertTrue((out / "preprocessor_config.json").is_file())

    def test_clef_source_missing_joint_head_weights_is_refused_during_convert(self):
        src = _build_mini_clef_checkpoint(
            self.tmp / "src_partial_clef", routing_layers=1, layers=2
        )
        (src / "joint_head.safetensors").unlink()
        with self.assertRaises(DriveError) as caught:
            convert_model(
                src, self.tmp / "out_partial_clef", preset="q4", quantize_backend="stdlib"
            )
        self.assertIn("joint_head.safetensors", str(caught.exception))

    def test_stock_qwen3_5_vlm_accepts_processor_config_and_rejects_missing_chat_template(self):
        src_proc = _build_mini_vlm_checkpoint(self.tmp / "src_stock_proc")
        (src_proc / "preprocessor_config.json").unlink()
        (src_proc / "video_preprocessor_config.json").unlink()
        (src_proc / "processor_config.json").write_text("{}", encoding="utf-8")

        out_proc = self.tmp / "out_stock_proc"
        convert_model(src_proc, out_proc, preset="q4", quantize_backend="stdlib")
        self.assertEqual(validate_output(out_proc), ())
        self.assertTrue((out_proc / "processor_config.json").is_file())

        # Standard generative qwen3_5 VLM still requires chat_template.jinja and generation_config.json.
        (out_proc / "chat_template.jinja").unlink()
        findings = validate_output(out_proc)
        self.assertTrue(
            any("chat_template.jinja" in f.file or "chat_template.jinja" in f.detail for f in findings),
            f"expected missing chat_template.jinja finding, got: {findings}",
        )

        # And convert_model refuses standard VLM missing chat_template.jinja.
        (src_proc / "chat_template.jinja").unlink()
        with self.assertRaises(DriveError):
            convert_model(
                src_proc,
                self.tmp / "out_stock_missing_tpl",
                preset="q4",
                quantize_backend="stdlib",
            )


class JointHeadValidationTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def _convert_valid_clef(
        self, name: str = "case", *, routing_layers: int = 2, layers: int = 4
    ) -> Path:
        src = _build_mini_clef_checkpoint(
            self.tmp / f"src_{name}_{routing_layers}_{layers}",
            routing_layers=routing_layers,
            layers=layers,
        )
        out = self.tmp / f"out_{name}_{routing_layers}_{layers}"
        convert_model(src, out, preset="q5-dynamic", quantize_backend="stdlib")
        self.assertEqual(validate_output(out), ())
        return out

    def test_valid_clef_with_both_2_4_and_1_2_configs_pass(self):
        out24 = self._convert_valid_clef("valid24", routing_layers=2, layers=4)
        self.assertEqual(main(["validate", "--out", str(out24)]), 0)
        self._convert_valid_clef("valid12", routing_layers=1, layers=2)

    def test_missing_joint_head_safetensors_or_config_is_refused(self):
        out1 = self._convert_valid_clef("no_weights", routing_layers=1, layers=2)
        (out1 / "joint_head.safetensors").unlink()
        findings1 = validate_output(out1)
        self.assertTrue(
            any("joint_head.safetensors" in f.file for f in findings1),
            f"expected missing joint_head.safetensors finding, got: {findings1}",
        )

        out2 = self._convert_valid_clef("no_cfg", routing_layers=1, layers=2)
        (out2 / "joint_head_config.json").unlink()
        findings2 = validate_output(out2)
        self.assertTrue(
            any("joint_head_config.json" in f.file for f in findings2),
            f"expected missing joint_head_config.json finding, got: {findings2}",
        )

    def test_truncated_joint_head_safetensors_is_refused(self):
        out = self._convert_valid_clef("trunc", routing_layers=1, layers=2)
        jh_path = out / "joint_head.safetensors"
        raw = jh_path.read_bytes()
        jh_path.write_bytes(raw[:-16])
        findings = validate_output(out)
        self.assertTrue(
            any("joint_head.safetensors" in f.file for f in findings),
            f"expected truncated joint_head.safetensors finding, got: {findings}",
        )

    def test_wrong_dtype_missing_or_wrong_shape_in_joint_head_is_refused(self):
        out_dtype = self._convert_valid_clef("dtype", routing_layers=1, layers=2)
        specs = [
            (name, "F32" if name == "prior_logit_scale" else "BF16", shape)
            for name, shape in _expected_joint_head_specs(
                hidden_size=64, width=16, routing_layers=1, layers=2, feedforward=32
            )
        ]
        _write_joint_head_safetensors(out_dtype / "joint_head.safetensors", specs)
        findings_dtype = validate_output(out_dtype)
        self.assertTrue(
            any(
                f.file == "joint_head.safetensors"
                and f.key == "prior_logit_scale"
                and "BF16" in f.detail
                for f in findings_dtype
            ),
            f"expected BF16 dtype finding, got: {findings_dtype}",
        )

        out_missing = self._convert_valid_clef("missing", routing_layers=1, layers=2)
        specs_missing = [
            (name, "BF16", shape)
            for name, shape in _expected_joint_head_specs(
                hidden_size=64, width=16, routing_layers=1, layers=2, feedforward=32
            )
            if name != "residual_gate"
        ]
        _write_joint_head_safetensors(out_missing / "joint_head.safetensors", specs_missing)
        findings_missing = validate_output(out_missing)
        self.assertTrue(
            any(
                f.file == "joint_head.safetensors" and f.key == "residual_gate"
                for f in findings_missing
            ),
            f"expected missing tensor finding, got: {findings_missing}",
        )

        out_shape = self._convert_valid_clef("shape", routing_layers=1, layers=2)
        specs_shape = [
            (
                name,
                "BF16",
                (4, 16) if name == "type_embedding.weight" else shape,
            )
            for name, shape in _expected_joint_head_specs(
                hidden_size=64, width=16, routing_layers=1, layers=2, feedforward=32
            )
        ]
        _write_joint_head_safetensors(out_shape / "joint_head.safetensors", specs_shape)
        findings_shape = validate_output(out_shape)
        self.assertTrue(
            any(
                f.file == "joint_head.safetensors"
                and f.key == "type_embedding.weight"
                and "shape" in f.detail
                for f in findings_shape
            ),
            f"expected shape mismatch finding, got: {findings_shape}",
        )

    def test_mismatched_hidden_size_and_bad_heads_divisibility_are_refused(self):
        out = self._convert_valid_clef("dims", routing_layers=1, layers=2)
        cfg_path = out / "joint_head_config.json"
        jh_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        jh_cfg["hidden_size"] = 128
        jh_cfg["heads"] = 3  # 16 % 3 != 0
        cfg_path.write_text(json.dumps(jh_cfg), encoding="utf-8")
        findings = validate_output(out)
        self.assertTrue(
            any(f.file == "joint_head_config.json" and f.key == "hidden_size" for f in findings),
            f"expected hidden_size mismatch finding, got: {findings}",
        )
        self.assertTrue(
            any(f.file == "joint_head_config.json" and f.key == "heads" for f in findings),
            f"expected width % heads finding, got: {findings}",
        )

    def test_joint_head_tensor_leaked_into_weight_map_is_refused(self):
        out = self._convert_valid_clef("leak", routing_layers=1, layers=2)
        st_path = out / SAFETENSORS_INDEX_NAME
        st_doc = json.loads(st_path.read_text(encoding="utf-8"))
        st_doc["weight_map"]["residual_gate"] = "joint_head.safetensors"
        st_path.write_text(json.dumps(st_doc), encoding="utf-8")

        idx_path = out / "index.json"
        idx_doc = json.loads(idx_path.read_text(encoding="utf-8"))
        idx_doc["weight_map"]["residual_gate"] = "joint_head.safetensors"
        idx_path.write_text(json.dumps(idx_doc), encoding="utf-8")

        findings = validate_output(out)
        self.assertTrue(
            any(f.key == "residual_gate" and "weight_map" in f.detail for f in findings),
            f"expected leaked weight_map finding, got: {findings}",
        )

    def test_clef_missing_processor_config_is_refused_by_validate(self):
        out = self._convert_valid_clef("no_proc", routing_layers=1, layers=2)
        (out / "processor_config.json").unlink()
        findings = validate_output(out)
        self.assertTrue(
            any("preprocessor_config.json" in f.file for f in findings),
            f"expected missing processor/preprocessor config finding, got: {findings}",
        )


class ClefModelCardTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def test_clef_conversion_writes_decision_model_card_with_joint_head_size_and_systemone(self):
        src = _build_mini_clef_checkpoint(
            self.tmp / "src_clef", routing_layers=2, layers=4
        )
        out = self.tmp / "out_clef"
        summary = convert_model(
            src,
            out,
            preset="q5-dynamic",
            source_repo="Cloudflare/clef-flash",
            quantize_backend="stdlib",
        )
        card = (out / "README.md").read_text(encoding="utf-8")
        self.assertIn("license: apache-2.0", card)
        self.assertIn("base_model:\n  - Cloudflare/clef-flash", card)
        self.assertIn("base_model_relation: quantized", card)
        self.assertNotIn("mlx-vlm", card)
        self.assertNotIn("genie generate", card)
        self.assertIn("genie serve", card)
        self.assertIn("POST /v1/systemone", card)
        self.assertIn("joint_head.safetensors", card)

        # Standalone upload specializes --model-hf while preserving Clef card content.
        _prepare_model_card_for_upload(out, "gpustack/Clef-Flash-MLX-5bit-dynamic")
        updated = (out / "README.md").read_text(encoding="utf-8")
        self.assertIn("genie serve --model-hf gpustack/Clef-Flash-MLX-5bit-dynamic", updated)
        self.assertNotIn("genie generate", updated)

        # Total size rendered by Clef card includes joint_head.safetensors.
        jh_bytes = (out / "joint_head.safetensors").stat().st_size
        backbone_bytes = 5 * (1024 ** 3)
        rendered = render_model_card(
            source_label="Cloudflare/clef-flash",
            quantization={"mode": "affine", "bits": 5, "group_size": 64},
            method="rtn",
            preset="q5-dynamic",
            repo_id="gpustack/Clef-Flash-MLX-5bit-dynamic",
            source_license="apache-2.0",
            model_type="qwen3_5",
            is_vlm=True,
            total_size=backbone_bytes,
            shard_count=4,
            is_decision=True,
            joint_head_size=jh_bytes,
        )
        self.assertIn("base_model:\n  - Cloudflare/clef-flash", rendered)
        self.assertIn("base_model_relation: quantized", rendered)
        self.assertIn("license: apache-2.0", rendered)
        self.assertNotIn("mlx-vlm", rendered)
        self.assertNotIn("genie generate", rendered)
        self.assertIn("/v1/systemone", rendered)
        expected_gib = (backbone_bytes + jh_bytes) / (1024 ** 3)
        self.assertIn(f"~{expected_gib:.2f} GiB weights", rendered)

        # Verify ensure_model_card auto-detects joint_head_config.json when README.md is absent.
        (out / "README.md").unlink()
        created = ensure_model_card(
            out,
            source_label="Cloudflare/clef-flash",
            quantization=summary["quantization"],
            method="rtn",
            preset="q5-dynamic",
            model_type="qwen3_5",
            is_vlm=True,
            total_size=10 * (1024 ** 3),
            shard_count=1,
        )
        self.assertTrue(created)
        regen = (out / "README.md").read_text(encoding="utf-8")
        self.assertNotIn("mlx-vlm", regen)
        self.assertNotIn("genie generate", regen)
        self.assertIn("POST /v1/systemone", regen)
        expected_regen_gib = (10 * (1024 ** 3) + jh_bytes) / (1024 ** 3)
        self.assertIn(f"~{expected_regen_gib:.2f} GiB weights", regen)


if __name__ == "__main__":
    unittest.main()
