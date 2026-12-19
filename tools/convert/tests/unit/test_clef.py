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
from .test_qwen4 import _build_mini_qwen4_checkpoint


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

    def test_clef_model_card_derives_sample_name_from_repo_or_source(self):
        card_clef2 = render_model_card(
            source_label="Cloudflare/clef-2",
            quantization={"mode": "affine", "bits": 4, "group_size": 64},
            method="rtn",
            preset="q4-dynamic",
            repo_id="gpustack/Clef-2-MLX-4bit-dynamic",
            source_license="apache-2.0",
            model_type="qwen4_moe",
            is_vlm=True,
            is_decision=True,
            joint_head_size=218 * (1024 ** 2),
        )
        self.assertIn('"model": "clef-2"', card_clef2)
        self.assertIn("coherent 4-track prefix caching", card_clef2)
        self.assertNotIn("coherent 3-track prefix caching", card_clef2)
        self.assertNotIn("clef-flash", card_clef2)

        card_clef2_no_repo = render_model_card(
            source_label="Cloudflare/clef-2",
            quantization={"mode": "affine", "bits": 4, "group_size": 64},
            method="rtn",
            preset="q4-dynamic",
            source_license="apache-2.0",
            model_type="qwen4_moe",
            is_vlm=True,
            is_decision=True,
            joint_head_size=218 * (1024 ** 2),
        )
        self.assertIn('"model": "clef-2"', card_clef2_no_repo)
        self.assertNotIn("clef-flash", card_clef2_no_repo)

        card_flash = render_model_card(
            source_label="Cloudflare/clef-flash",
            quantization={"mode": "affine", "bits": 5, "group_size": 64},
            method="rtn",
            preset="q5-dynamic",
            repo_id="gpustack/Clef-Flash-MLX-5bit-dynamic",
            source_license="apache-2.0",
            model_type="qwen3_5",
            is_vlm=True,
            is_decision=True,
            joint_head_size=200 * (1024 ** 2),
        )
        self.assertIn('"model": "clef-flash"', card_flash)
        self.assertIn("coherent 3-track prefix caching", card_flash)
        self.assertNotIn("coherent 4-track prefix caching", card_flash)

        card_flash_no_repo = render_model_card(
            source_label="Cloudflare/clef-flash",
            quantization={"mode": "affine", "bits": 5, "group_size": 64},
            method="rtn",
            preset="q5-dynamic",
            source_license="apache-2.0",
            model_type="qwen3_5",
            is_vlm=True,
            is_decision=True,
            joint_head_size=200 * (1024 ** 2),
        )
        self.assertIn('"model": "clef-flash"', card_flash_no_repo)


def _write_sparse_joint_head_safetensors(
    path: Path,
    specs: list[tuple[str, str, tuple[int, ...]]],
    *,
    unalign_header_to_8: bool = True,
) -> None:
    """Write a sparse valid-header safetensors file for large dimension validation checks."""
    header: dict = {}
    offset = 0
    for name, dtype, shape in sorted(specs, key=lambda x: x[0]):
        numel = 1
        for dim in shape:
            numel *= dim
        item_bytes = 4 if dtype in ("F32", "U32", "I32") else 2
        nbytes = numel * item_bytes
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    blob = json.dumps(header, separators=(",", ":")).encode("utf-8")
    if unalign_header_to_8:
        pad = (8 - (8 + len(blob)) % 16) % 16
        blob += b" " * pad
    prefix = struct.pack("<Q", len(blob)) + blob
    with path.open("wb") as fh:
        fh.write(prefix)
        fh.truncate(len(prefix) + offset)


def _build_mini_qwen4_clef_checkpoint(
    root: Path,
    *,
    routing_layers: int = 2,
    layers: int = 4,
    width: int = 16,
    heads: int = 4,
    feedforward: int = 32,
    include_joint_schema_model: bool = True,
    tiktoken_only: bool = True,
) -> Path:
    """Build a synthetic Qwen4 Clef checkpoint matching Cloudflare/clef-2 layout."""
    import base64

    src, _ = _build_mini_qwen4_checkpoint(root, include_mtp=True)
    for absent_name in (
        "preprocessor_config.json",
        "chat_template.jinja",
        "generation_config.json",
    ):
        if (src / absent_name).exists():
            (src / absent_name).unlink()

    if tiktoken_only:
        (src / "tokenizer.json").unlink()
        tok_lines = [
            f"{base64.b64encode(bytes([b])).decode('ascii')} {b}"
            for b in range(256)
        ]
        (src / "tiktoken.model").write_text(
            "\n".join(tok_lines) + "\n", encoding="utf-8"
        )
        (src / "tokenizer_config.json").write_text(
            json.dumps(
                {
                    "tokenizer_class": "Qwen4Tokenizer",
                    "added_tokens_decoder": {
                        "248044": {
                            "content": "<|im_start|>",
                            "special": True,
                        },
                        "248045": {
                            "content": "<|im_end|>",
                            "special": True,
                        },
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    (src / "processor_config.json").write_text(
        json.dumps(
            {
                "processor_class": "Qwen4VLProcessor",
                "image_processor": {"image_processor_type": "Qwen4VLImageProcessor"},
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    hidden_size = 64  # matches _build_mini_qwen4_checkpoint text_config.hidden_size
    (src / "joint_head_config.json").write_text(
        json.dumps(
            {
                "hidden_size": hidden_size,
                "width": width,
                "routing_layers": routing_layers,
                "layers": layers,
                "heads": heads,
                "feedforward": feedforward,
                "dropout": 0.1,
            },
            indent=2,
        ),
        encoding="utf-8",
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
    _write_joint_head_safetensors(src / "joint_head.safetensors", specs)
    if include_joint_schema_model:
        (src / "joint_schema_model.py").write_text(
            '"""Reference Qwen4 JointSchemaHead module."""\n', encoding="utf-8"
        )
    return src


class Qwen4ClefSharedHelpersTest(unittest.TestCase):
    def test_shared_clef_helpers_hoisted_to_models_package(self):
        from convert.convert import models
        from convert.convert.models import qwen3_5

        self.assertEqual(models.JOINT_HEAD_CONFIG_NAME, "joint_head_config.json")
        self.assertEqual(models.JOINT_HEAD_WEIGHTS_NAME, "joint_head.safetensors")
        self.assertEqual(models.JOINT_SCHEMA_MODULE_NAME, "joint_schema_model.py")
        self.assertIs(qwen3_5.JOINT_HEAD_CONFIG_NAME, models.JOINT_HEAD_CONFIG_NAME)
        self.assertIs(qwen3_5.JOINT_HEAD_WEIGHTS_NAME, models.JOINT_HEAD_WEIGHTS_NAME)
        self.assertIs(qwen3_5.is_clef_checkpoint, models.is_clef_checkpoint)
        self.assertIs(
            qwen3_5.expected_joint_head_tensor_shapes,
            models.expected_joint_head_tensor_shapes,
        )

        # Verify Cloudflare/clef-2 dimensions yield exactly 122 BF16 tensors.
        shapes = models.expected_joint_head_tensor_shapes(
            hidden_size=2048,
            width=1024,
            routing_layers=2,
            layers=4,
            feedforward=4096,
        )
        self.assertEqual(len(shapes), 122)
        self.assertEqual(shapes["hidden_norm.weight"], (2048,))
        self.assertEqual(shapes["memory_projection.weight"], (1024, 2048))
        self.assertEqual(shapes["residual_scorer.0.weight"], (1024, 4096))


class Qwen4ClefConversionAndValidationTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def _convert_valid_qwen4_clef(self, name: str = "valid", **kwargs) -> tuple[Path, Path, dict]:
        src = _build_mini_qwen4_clef_checkpoint(self.tmp / f"src_{name}", **kwargs)
        out = self.tmp / f"out_{name}"
        summary = convert_model(
            src,
            out,
            preset="q4-dynamic",
            source_repo="Cloudflare/clef-2",
            quantize_backend="stdlib",
        )
        return src, out, summary

    def test_qwen4_clef_converts_copies_companions_synthesizes_tokenizer_and_drops_mtp(self):
        src, out, summary = self._convert_valid_qwen4_clef("full")
        self.assertEqual(validate_output(out), ())

        # Companion files copied verbatim; tokenizer.json synthesized from tiktoken.model.
        self.assertTrue((out / "joint_head_config.json").is_file())
        self.assertTrue((out / "joint_schema_model.py").is_file())
        self.assertTrue((out / "processor_config.json").is_file())
        self.assertTrue((out / "tiktoken.model").is_file())
        self.assertTrue((out / "tokenizer.json").is_file())
        tok_doc = json.loads((out / "tokenizer.json").read_text(encoding="utf-8"))
        self.assertEqual(tok_doc["model"]["type"], "BPE")
        self.assertTrue(tok_doc["model"]["ignore_merges"])

        # joint_head.safetensors copied byte-for-byte verbatim BF16, 122 tensors, never quantized.
        self.assertEqual(
            (src / "joint_head.safetensors").read_bytes(),
            (out / "joint_head.safetensors").read_bytes(),
        )
        jh_hdr = read_header(out / "joint_head.safetensors")
        self.assertEqual(len(jh_hdr.entries), 122)
        self.assertTrue(all(e.dtype == "BF16" for e in jh_hdr.entries))

        # No joint_head leak and no mtp.* tensors in weight_map.
        idx = json.loads((out / "index.json").read_text(encoding="utf-8"))
        st_idx = json.loads((out / SAFETENSORS_INDEX_NAME).read_text(encoding="utf-8"))
        self.assertEqual(idx["weight_map"], st_idx["weight_map"])
        self.assertEqual(st_idx["metadata"]["total_size"], summary["total_size"])
        for key in idx["weight_map"]:
            self.assertFalse(key.startswith("mtp."), f"leaked mtp key: {key}")
            self.assertNotIn("evidence_layers", key)
            self.assertNotIn("residual_scorer", key)
            self.assertNotIn("joint_logit_scale", key)
        self.assertEqual(summary["mtp"]["retained"], False)

        # Model card reflects clef-2 (not clef-flash) and decision metadata.
        card = (out / "README.md").read_text(encoding="utf-8")
        self.assertIn("base_model:\n  - Cloudflare/clef-2", card)
        self.assertIn('"model": "clef-2"', card)
        self.assertIn("coherent 4-track prefix caching", card)
        self.assertNotIn("coherent 3-track prefix caching", card)
        self.assertNotIn("clef-flash", card)
        self.assertIn("POST /v1/systemone", card)

    def test_qwen4_clef_missing_optional_joint_schema_model_succeeds(self):
        _, out, _ = self._convert_valid_qwen4_clef(
            "no_py", include_joint_schema_model=False
        )
        self.assertEqual(validate_output(out), ())
        self.assertFalse((out / "joint_schema_model.py").exists())

    def test_qwen4_clef_missing_joint_head_weights_is_refused(self):
        src = _build_mini_qwen4_clef_checkpoint(self.tmp / "src_no_jh")
        (src / "joint_head.safetensors").unlink()
        with self.assertRaises(DriveError) as caught:
            convert_model(
                src,
                self.tmp / "out_no_jh",
                preset="q4-dynamic",
                quantize_backend="stdlib",
            )
        self.assertIn("joint_head.safetensors", str(caught.exception))

    def test_non_clef_qwen4_runtime_files_unchanged_and_pure_text_validation_passes(self):
        from convert.convert.models import QWEN4
        from convert.convert.models.qwen4 import (
            QWEN4_OPTIONAL_RUNTIME_FILES,
            QWEN4_REQUIRED_RUNTIME_FILES,
        )

        src_plain, _ = _build_mini_qwen4_checkpoint(self.tmp / "src_plain")
        cfg = json.loads((src_plain / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(
            QWEN4.resolve_runtime_files(cfg, src_plain),
            (QWEN4_REQUIRED_RUNTIME_FILES, QWEN4_OPTIONAL_RUNTIME_FILES),
        )

        # Pure-text Qwen4 checkpoint passes validate_output without processor/preprocessor configs.
        src_text, _ = _build_mini_qwen4_checkpoint(self.tmp / "src_text")
        text_cfg = json.loads((src_text / "config.json").read_text(encoding="utf-8"))
        text_cfg.pop("vision_config", None)
        (src_text / "config.json").write_text(json.dumps(text_cfg), encoding="utf-8")
        (src_text / "preprocessor_config.json").unlink()
        out_text = self.tmp / "out_text"
        convert_model(src_text, out_text, preset="q4-dynamic", quantize_backend="stdlib")
        self.assertEqual(validate_output(out_text), ())

        # Non-Clef Qwen4 VLM missing both processor_config.json and preprocessor_config.json fails validate.
        out_vlm = self.tmp / "out_vlm_no_proc"
        convert_model(src_plain, out_vlm, preset="q4-dynamic", quantize_backend="stdlib")
        self.assertEqual(validate_output(out_vlm), ())
        (out_vlm / "preprocessor_config.json").unlink()
        findings = validate_output(out_vlm)
        self.assertTrue(
            any(
                f.file in ("processor_config.json", "preprocessor_config.json")
                for f in findings
            ),
            f"expected missing processor/preprocessor config finding for Qwen4 VLM, got: {findings}",
        )

    def test_validate_qwen4_clef_accepts_hidden_2048_122_bf16_tensors(self):
        _, out, _ = self._convert_valid_qwen4_clef("h2048")
        cfg_path = out / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg["text_config"]["hidden_size"] = 2048
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

        (out / "joint_head_config.json").write_text(
            json.dumps(
                {
                    "hidden_size": 2048,
                    "width": 1024,
                    "routing_layers": 2,
                    "layers": 4,
                    "heads": 16,
                    "feedforward": 4096,
                    "dropout": 0.1,
                }
            ),
            encoding="utf-8",
        )
        specs = [
            (name, "BF16", shape)
            for name, shape in _expected_joint_head_specs(
                hidden_size=2048,
                width=1024,
                routing_layers=2,
                layers=4,
                feedforward=4096,
            )
        ]
        self.assertEqual(len(specs), 122)
        _write_sparse_joint_head_safetensors(out / "joint_head.safetensors", specs)
        self.assertEqual(validate_output(out), ())

    def test_validate_qwen4_clef_negative_controls(self):
        # 1. Missing joint_head.safetensors
        _, out_missing_jh, _ = self._convert_valid_qwen4_clef("neg_missing_jh")
        (out_missing_jh / "joint_head.safetensors").unlink()
        findings = validate_output(out_missing_jh)
        self.assertTrue(
            any(f.file == "joint_head.safetensors" for f in findings),
            f"expected missing joint_head.safetensors finding, got: {findings}",
        )

        # 2. Non-BF16 (quantized/F32) tensor inside joint_head.safetensors
        _, out_bad_dtype, _ = self._convert_valid_qwen4_clef("neg_bad_dtype")
        specs_bad_dtype = [
            (name, "U32" if name == "memory_projection.weight" else "BF16", shape)
            for name, shape in _expected_joint_head_specs(
                hidden_size=64, width=16, routing_layers=2, layers=4, feedforward=32
            )
        ]
        _write_joint_head_safetensors(out_bad_dtype / "joint_head.safetensors", specs_bad_dtype)
        findings = validate_output(out_bad_dtype)
        self.assertTrue(
            any(
                f.file == "joint_head.safetensors"
                and f.key == "memory_projection.weight"
                and "BF16" in f.detail
                for f in findings
            ),
            f"expected BF16 dtype finding, got: {findings}",
        )

        # 3. Leaked joint_head key in weight_map
        _, out_leak, _ = self._convert_valid_qwen4_clef("neg_leak")
        for idx_name in ("index.json", SAFETENSORS_INDEX_NAME):
            p = out_leak / idx_name
            doc = json.loads(p.read_text(encoding="utf-8"))
            doc["weight_map"]["residual_gate"] = "joint_head.safetensors"
            p.write_text(json.dumps(doc), encoding="utf-8")
        findings = validate_output(out_leak)
        self.assertTrue(
            any(f.key == "residual_gate" and "weight_map" in f.detail for f in findings),
            f"expected weight_map leak finding, got: {findings}",
        )

        # 4. hidden_size mismatch between config.json and joint_head_config.json
        _, out_hdim, _ = self._convert_valid_qwen4_clef("neg_hdim")
        jh_cfg_path = out_hdim / "joint_head_config.json"
        jh_cfg = json.loads(jh_cfg_path.read_text(encoding="utf-8"))
        jh_cfg["hidden_size"] = 2048
        jh_cfg_path.write_text(json.dumps(jh_cfg), encoding="utf-8")
        findings = validate_output(out_hdim)
        self.assertTrue(
            any(f.file == "joint_head_config.json" and f.key == "hidden_size" for f in findings),
            f"expected hidden_size mismatch finding, got: {findings}",
        )

        # 5. Missing processor_config.json on Qwen4 Clef (with preprocessor_config.json absent)
        _, out_no_proc, _ = self._convert_valid_qwen4_clef("neg_no_proc")
        (out_no_proc / "processor_config.json").unlink()
        findings = validate_output(out_no_proc)
        self.assertTrue(
            any(
                f.file in ("processor_config.json", "preprocessor_config.json")
                for f in findings
            ),
            f"expected missing processor/preprocessor config finding, got: {findings}",
        )

        # 6. Invalid JSON and non-object JSON in processor_config.json on Qwen4 Clef
        _, out_bad_proc, _ = self._convert_valid_qwen4_clef("neg_bad_proc")
        (out_bad_proc / "processor_config.json").write_text("{broken", encoding="utf-8")
        findings = validate_output(out_bad_proc)
        self.assertTrue(
            any(f.file == "processor_config.json" for f in findings),
            f"expected corrupt processor_config.json finding, got: {findings}",
        )
        (out_bad_proc / "processor_config.json").write_text("[]", encoding="utf-8")
        findings = validate_output(out_bad_proc)
        self.assertTrue(
            any(
                f.file == "processor_config.json" and "not a JSON object" in f.detail
                for f in findings
            ),
            f"expected non-object processor_config.json finding, got: {findings}",
        )


if __name__ == "__main__":
    unittest.main()
