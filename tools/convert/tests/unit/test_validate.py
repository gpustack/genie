"""The output validator against the committed shard fixtures and negative controls.

Verifies:
- Pure MLX 64B-header-padded fixture produces zero findings
- Holes, trailing bytes, forbidden `__genie_align_*` virtual keys, unaligned
  `data_base % 64 != 0`, unaligned GPU weight `file_offset % 16 != 0`, and
  missing/tampered `model.safetensors.index.json` are all refused.
"""

import json
import struct
import tempfile
import unittest
from pathlib import Path

from convert.convert.layout import ALIGNMENT, PAD_PREFIX
from convert.convert.validate import (
    SAFETENSORS_INDEX_NAME,
    _validate_shard,
    validate_output,
)

# unit -> tests -> convert, and the fixtures sit beside the package.
FIXTURES = Path(__file__).resolve().parent.parent.parent / "fixtures" / "writer"

VALID = FIXTURES / "valid-indexed-padding.safetensors"
NEGATIVE_HOLE = FIXTURES / "negative-hole.safetensors"
NEGATIVE_TRAILING = FIXTURES / "negative-trailing.safetensors"


def _write_raw_shard(
    path: Path,
    entries: list[tuple[str, str, list[int], bytes]],
    *,
    pad_header_to_64: bool = True,
) -> None:
    doc = {}
    body = bytearray()
    offset = 0
    for name, dtype, shape, payload in entries:
        doc[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + len(payload)],
        }
        offset += len(payload)
        body.extend(payload)
    header = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    if pad_header_to_64:
        header += b" " * ((-(8 + len(header))) % ALIGNMENT)
    elif (8 + len(header)) % ALIGNMENT == 0:
        header += b" "
    path.write_bytes(struct.pack("<Q", len(header)) + header + bytes(body))


class ShardValidationTest(unittest.TestCase):
    def test_the_valid_fixture_produces_no_finding(self):
        findings, reals, paddings, real_bytes = _validate_shard(VALID)
        self.assertEqual(findings, [])
        self.assertEqual(paddings, {})
        self.assertGreater(len(reals), 0)
        self.assertEqual(real_bytes, VALID.stat().st_size - _data_start(VALID))
        self.assertEqual(_data_start(VALID) % ALIGNMENT, 0)

    def test_the_hole_fixture_is_refused(self):
        findings, _, _, _ = _validate_shard(NEGATIVE_HOLE)
        self.assertTrue(
            any("preceding entry ended" in finding.detail for finding in findings),
            f"no contiguity finding in: {findings}",
        )

    def test_the_trailing_fixture_is_refused(self):
        findings, _, _, _ = _validate_shard(NEGATIVE_TRAILING)
        self.assertTrue(
            any("last entry ends" in finding.detail for finding in findings),
            f"no trailing finding in: {findings}",
        )

    def test_forbidden_genie_align_virtual_key_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            shard = Path(tmp) / "legacy.safetensors"
            _write_raw_shard(
                shard,
                [
                    ("model.w", "U32", [4, 8], b"\x00" * 128),
                    (f"{PAD_PREFIX}000000", "U8", [64], b"\x00" * 64),
                ],
                pad_header_to_64=True,
            )
            findings, _, _, _ = _validate_shard(shard)
            self.assertTrue(
                any("forbidden virtual padding key" in f.detail for f in findings),
                f"expected forbidden virtual padding finding, got: {findings}",
            )

    def test_unaligned_data_start_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            shard = Path(tmp) / "unaligned_hdr.safetensors"
            _write_raw_shard(
                shard,
                [("model.w", "U32", [4, 8], b"\x00" * 128)],
                pad_header_to_64=False,
            )
            findings, _, _, _ = _validate_shard(shard)
            self.assertTrue(
                any("data start" in f.detail for f in findings),
                f"expected data start alignment finding, got: {findings}",
            )

    def test_unaligned_gpu_weight_offset_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            shard = Path(tmp) / "unaligned_w.safetensors"
            # Place a 10-byte 1D tensor ahead of a 2D U32 weight so file_offset % 16 == 10.
            _write_raw_shard(
                shard,
                [
                    ("model.bias", "BF16", [5], b"\x00" * 10),
                    ("model.w", "U32", [4, 8], b"\x00" * 128),
                ],
                pad_header_to_64=True,
            )
            findings, _, _, _ = _validate_shard(shard)
            self.assertTrue(
                any("not a multiple of 16" in f.detail and f.key == "model.w" for f in findings),
                f"expected 16B weight alignment finding, got: {findings}",
            )

    def test_missing_and_mismatched_safetensors_index_are_refused(self):
        from convert.convert.drive import convert_model
        from .test_mixed_precision import _build_mini_vlm_checkpoint

        with tempfile.TemporaryDirectory() as tmp:
            src = _build_mini_vlm_checkpoint(Path(tmp) / "src")
            out = Path(tmp) / "out"
            convert_model(src, out, preset="q4", quantize_backend="stdlib")
            self.assertEqual(validate_output(out), ())

            st_idx = out / SAFETENSORS_INDEX_NAME
            self.assertTrue(st_idx.is_file())
            saved = st_idx.read_text(encoding="utf-8")

            # Missing model.safetensors.index.json -> refused.
            st_idx.unlink()
            findings = validate_output(out)
            self.assertTrue(
                any(f.file == SAFETENSORS_INDEX_NAME for f in findings),
                f"expected missing {SAFETENSORS_INDEX_NAME} finding, got: {findings}",
            )

            # Tampered total_size -> refused.
            doc = json.loads(saved)
            doc["metadata"]["total_size"] = 1
            st_idx.write_text(json.dumps(doc), encoding="utf-8")
            findings = validate_output(out)
            self.assertTrue(
                any(f.key == "metadata.total_size" for f in findings),
                f"expected total_size finding, got: {findings}",
            )

    def test_an_empty_output_directory_names_the_missing_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            findings = validate_output(tmp)
            self.assertEqual(len(findings), 1)
            self.assertIn("no index", findings[0].detail)

    def test_false_override_rejects_scales_biases_or_non_bf16_weight_dtype(self):
        from convert.convert.drive import convert_model
        from convert.convert.reader import read_header, read_payload
        from .test_mixed_precision import _build_mini_vlm_checkpoint

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = _build_mini_vlm_checkpoint(tmp_path / "src")

            # Case 1: config.json marks a quantized module as false while .scales/.biases still exist.
            out_scales = tmp_path / "out_scales"
            convert_model(src, out_scales, preset="q4-dynamic", quantize_backend="stdlib")
            self.assertEqual(validate_output(out_scales), ())

            cfg_path = out_scales / "config.json"
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            target_mod = "model.language_model.layers.0.linear_attn.in_proj_a"
            cfg["quantization"][target_mod] = False
            cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

            findings = validate_output(out_scales)
            self.assertTrue(
                any(
                    target_mod in f.key and ".scales/.biases" in f.detail
                    for f in findings
                ),
                f"expected config.json false-override .scales/.biases rejection, got: {findings}",
            )
            self.assertTrue(
                any(
                    f.key == f"{target_mod}.weight" and "U32" in f.detail and "BF16" in f.detail
                    for f in findings
                ),
                f"expected config.json false-override non-BF16 (U32) rejection, got: {findings}",
            )

            # Case 2: module marked false in both config.json and index.json with stray .scales only.
            out_stray = tmp_path / "out_stray"
            convert_model(
                src,
                out_stray,
                preset="q4-dynamic",
                rules=(f"{target_mod}.weight:bf16",),
                quantize_backend="stdlib",
            )
            self.assertEqual(validate_output(out_stray), ())

            idx_doc = json.loads((out_stray / "index.json").read_text(encoding="utf-8"))
            shard_name = idx_doc["weight_map"][f"{target_mod}.weight"]
            shard_path = out_stray / shard_name
            hdr = read_header(shard_path)
            entries = [
                (e.name, e.dtype, list(e.shape), read_payload(shard_path, hdr, e))
                for e in hdr.entries
            ]
            # Inject a stray .scales tensor beside the BF16 weight.
            entries.append((f"{target_mod}.scales", "BF16", [4, 1], b"\x00" * 8))
            _write_raw_shard(shard_path, entries, pad_header_to_64=True)
            idx_doc["weight_map"][f"{target_mod}.scales"] = shard_name
            idx_doc["metadata"]["total_size"] += 8
            (out_stray / "index.json").write_text(json.dumps(idx_doc, indent=2), encoding="utf-8")
            st_idx = json.loads((out_stray / SAFETENSORS_INDEX_NAME).read_text(encoding="utf-8"))
            st_idx["weight_map"][f"{target_mod}.scales"] = shard_name
            st_idx["metadata"]["total_size"] += 8
            (out_stray / SAFETENSORS_INDEX_NAME).write_text(json.dumps(st_idx, indent=2), encoding="utf-8")

            findings_stray = validate_output(out_stray)
            self.assertTrue(
                any(
                    target_mod in f.key and ".scales/.biases" in f.detail
                    for f in findings_stray
                ),
                f"expected stray .scales rejection on false override, got: {findings_stray}",
            )

            # Case 3: module marked false has non-BF16 weight dtype (F32) in safetensors.
            out_f32 = tmp_path / "out_f32"
            convert_model(
                src,
                out_f32,
                preset="q4-dynamic",
                rules=(f"{target_mod}.weight:bf16",),
                quantize_backend="stdlib",
            )
            idx_f32 = json.loads((out_f32 / "index.json").read_text(encoding="utf-8"))
            shard_name3 = idx_f32["weight_map"][f"{target_mod}.weight"]
            shard_path3 = out_f32 / shard_name3
            hdr3 = read_header(shard_path3)
            entries3 = []
            delta = 0
            for e in hdr3.entries:
                payload = read_payload(shard_path3, hdr3, e)
                if e.name == f"{target_mod}.weight":
                    # Replace BF16 weight with F32 weight of same shape.
                    f32_bytes = b"\x00" * (len(payload) * 2)
                    delta = len(f32_bytes) - len(payload)
                    entries3.append((e.name, "F32", list(e.shape), f32_bytes))
                else:
                    entries3.append((e.name, e.dtype, list(e.shape), payload))
            _write_raw_shard(shard_path3, entries3, pad_header_to_64=True)
            idx_f32["metadata"]["total_size"] += delta
            (out_f32 / "index.json").write_text(json.dumps(idx_f32, indent=2), encoding="utf-8")
            st_idx3 = json.loads((out_f32 / SAFETENSORS_INDEX_NAME).read_text(encoding="utf-8"))
            st_idx3["metadata"]["total_size"] += delta
            (out_f32 / SAFETENSORS_INDEX_NAME).write_text(json.dumps(st_idx3, indent=2), encoding="utf-8")

            findings_f32 = validate_output(out_f32)
            self.assertTrue(
                any(
                    f.key == f"{target_mod}.weight" and "F32" in f.detail and "BF16" in f.detail
                    for f in findings_f32
                ),
                f"expected non-BF16 dtype rejection on false override, got: {findings_f32}",
            )


def _data_start(path: Path) -> int:
    (header_length,) = struct.unpack("<Q", path.read_bytes()[:8])
    return 8 + header_length


if __name__ == "__main__":
    unittest.main()
