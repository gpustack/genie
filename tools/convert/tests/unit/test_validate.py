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


def _data_start(path: Path) -> int:
    (header_length,) = struct.unpack("<Q", path.read_bytes()[:8])
    return 8 + header_length


if __name__ == "__main__":
    unittest.main()
