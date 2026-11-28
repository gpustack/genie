"""The output validator against the committed shard fixtures.

The committed fixtures give the gate both directions. The valid fixture
must produce no finding; each negative fixture must produce the finding
it was built to violate; and a corrupted copy of the valid fixture must
be rejected, so the padding checks are fed an input they must refuse.
"""

import shutil
import tempfile
import unittest
from pathlib import Path

from convert.convert.validate import _validate_shard, validate_output

# unit -> tests -> convert, and the fixtures sit beside the package.
FIXTURES = Path(__file__).resolve().parent.parent.parent / "fixtures" / "writer"

VALID = FIXTURES / "valid-indexed-padding.safetensors"
NEGATIVE_HOLE = FIXTURES / "negative-hole.safetensors"
NEGATIVE_TRAILING = FIXTURES / "negative-trailing.safetensors"


class ShardValidationTest(unittest.TestCase):
    def test_the_valid_fixture_produces_no_finding(self):
        findings, reals, paddings, real_bytes = _validate_shard(VALID)
        self.assertEqual(findings, [])
        self.assertGreater(len(reals), 0)
        self.assertEqual(
            real_bytes + sum(paddings.values()),
            VALID.stat().st_size - _data_start(VALID),
        )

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

    def test_a_corrupted_padding_byte_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / VALID.name
            shutil.copyfile(VALID, copy)
            blob = bytearray(copy.read_bytes())
            # The valid fixture's tail is a padding run; the last byte is
            # inside it. Flipping one bit must produce a padding finding.
            blob[-1] = 0xFF
            copy.write_bytes(bytes(blob))
            findings, _, paddings, _ = _validate_shard(copy)
            self.assertTrue(
                any("nonzero byte" in finding.detail for finding in findings),
                f"no padding finding in: {findings}",
            )

    def test_an_empty_output_directory_names_the_missing_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            findings = validate_output(tmp)
            self.assertEqual(len(findings), 1)
            self.assertIn("no index", findings[0].detail)


def _data_start(path: Path) -> int:
    import struct

    (header_length,) = struct.unpack("<Q", path.read_bytes()[:8])
    return 8 + header_length


if __name__ == "__main__":
    unittest.main()
