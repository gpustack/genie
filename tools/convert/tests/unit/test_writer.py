"""Shard writing, the committed fixtures and the standard reader.

`tools/convert/fixtures/writer/` holds four files this task generates
itself: a minimal synthetic source shard, the valid pure-MLX 64B-header-padded
layout, and two negative controls. None is copied from a model directory,
and none carries model tensor payload.

The reader checks run against the installed standard reader on the numpy
framework and the CPU. No device is touched, and no model is read.
"""

import json
import os
import shutil
import socket
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from convert.convert import layout
from convert.convert.layout import ALIGNMENT, PAD_PREFIX, WEIGHT_ALIGNMENT, TensorSpec
from convert.convert.writer import (
    ReservedPrefixError,
    SourceReadError,
    SourceTensor,
    WriteError,
    encode_shard,
    header_length_of,
    read_source_shard,
    write_shard,
)

FIXTURE_DIR = Path(__file__).resolve().parent.parent.parent / "fixtures" / "writer"
SOURCE_MINI = FIXTURE_DIR / "source-mini.safetensors"
VALID_INDEXED = FIXTURE_DIR / "valid-indexed-padding.safetensors"
NEGATIVE_HOLE = FIXTURE_DIR / "negative-hole.safetensors"
NEGATIVE_TRAILING = FIXTURE_DIR / "negative-trailing.safetensors"

# The fixture tensor set: exercises 64B-aligned (`s.c`), 16B-aligned (`s.a`),
# and small non-16B-multiple tail tensors (`s.b`, `s.d`, `s.e`).
SOURCE_TENSORS = (
    ("s.a", "F32", (24,), np.arange(24, dtype=np.float32)),
    ("s.b", "F16", (5,), np.arange(5, dtype=np.float16)),
    ("s.c", "F32", (16,), np.arange(100, 116, dtype=np.float32)),
    ("s.d", "U8", (3,), np.arange(3, dtype=np.uint8)),
    ("s.e", "F16", (4,), np.arange(7, 11, dtype=np.float16)),
)

TRAILING_BYTES = 128
TRAILING_FILL = 0x5A

FRAMEWORK = "numpy"
DEVICE = "cpu"


def standard_reader(path):
    """Yield `(name, dtype, shape, payload)` through the standard reader."""
    from safetensors.numpy import safe_open

    with safe_open(str(path), framework=FRAMEWORK, device=DEVICE) as handle:
        for key in handle.keys():
            yield (
                key,
                handle.get_slice(key).get_dtype(),
                tuple(handle.get_slice(key).get_shape()),
                handle.get_tensor(key).tobytes(),
            )


def save_safetensors(tensors, destination):
    """Write a safetensors file through the installed library."""
    from safetensors.numpy import save_file

    save_file(tensors, str(destination))


def build_source_mini(destination):
    """Write the synthetic source shard."""
    save_safetensors(
        {name: value for name, _, _, value in SOURCE_TENSORS}, destination
    )
    return Path(destination)


def build_valid_indexed(source, destination):
    """Write the valid pure-MLX 64B-header-padded layout from the source shard."""
    return write_shard(source, destination, reader=standard_reader)


def build_negative_hole(shard_bytes, drop=0):
    """Return `shard_bytes` with one tensor entry removed from the header.

    The data bytes are untouched and the header keeps its length, so the
    region now holds an unindexed hole. This is a deliberately invalid file
    built only for the negative control.
    """
    length = header_length_of(shard_bytes)
    header = shard_bytes[8 : 8 + length]
    data = shard_bytes[8 + length :]

    document = json.loads(header.decode("utf-8"))
    keys = list(document.keys())
    del document[keys[drop]]

    stripped = json.dumps(document, separators=(",", ":")).encode("utf-8")
    spaces = length - len(stripped)
    if spaces < 0:
        raise AssertionError("the reduced header no longer fits its length")
    return struct.pack("<Q", length) + stripped + b" " * spaces + data


def build_negative_trailing(shard_bytes, extra=TRAILING_BYTES):
    """Return `shard_bytes` plus unindexed trailing bytes."""
    return shard_bytes + bytes([TRAILING_FILL]) * extra


def regenerate(destination=None):
    """Regenerate all four fixtures and return the directory they are in."""
    directory = Path(destination) if destination else FIXTURE_DIR
    directory.mkdir(parents=True, exist_ok=True)
    source = build_source_mini(directory / SOURCE_MINI.name)
    written = build_valid_indexed(source, directory / VALID_INDEXED.name)
    shard_bytes = written.destination.read_bytes()
    (directory / NEGATIVE_HOLE.name).write_bytes(
        build_negative_hole(shard_bytes)
    )
    (directory / NEGATIVE_TRAILING.name).write_bytes(
        build_negative_trailing(shard_bytes)
    )
    return directory


def read_all(path):
    """Return every tensor the installed reader reports."""
    from safetensors.numpy import safe_open

    with safe_open(str(path), framework=FRAMEWORK, device=DEVICE) as handle:
        return {
            key: (handle.get_slice(key).get_dtype(), handle.get_tensor(key))
            for key in handle.keys()
        }


class FixtureTests(unittest.TestCase):
    def test_all_four_fixtures_are_committed(self):
        for path in (SOURCE_MINI, VALID_INDEXED, NEGATIVE_HOLE, NEGATIVE_TRAILING):
            with self.subTest(path=path.name):
                self.assertTrue(path.is_file(), f"{path.name} is not committed")

    def test_each_fixture_is_small(self):
        for path in (SOURCE_MINI, VALID_INDEXED, NEGATIVE_HOLE, NEGATIVE_TRAILING):
            with self.subTest(path=path.name):
                self.assertLessEqual(path.stat().st_size, 64 * 1024)

    def test_the_fixture_set_is_small(self):
        total = sum(
            path.stat().st_size
            for path in (
                SOURCE_MINI,
                VALID_INDEXED,
                NEGATIVE_HOLE,
                NEGATIVE_TRAILING,
            )
        )
        self.assertLessEqual(total, 1024 * 1024)

    def test_the_committed_fixtures_match_a_fresh_generation(self):
        directory = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        regenerate(directory)
        for name in (
            SOURCE_MINI.name,
            VALID_INDEXED.name,
            NEGATIVE_HOLE.name,
            NEGATIVE_TRAILING.name,
        ):
            with self.subTest(path=name):
                self.assertEqual(
                    (FIXTURE_DIR / name).read_bytes(),
                    (directory / name).read_bytes(),
                    msg=f"{name} is not the deterministic build of itself",
                )

    def test_source_mini_is_a_minimal_synthetic_shard(self):
        tensors = read_source_shard(SOURCE_MINI, standard_reader)
        self.assertEqual(
            [tensor.name for tensor in tensors],
            [name for name, _, _, _ in SOURCE_TENSORS],
        )
        for tensor, (_, dtype, shape, value) in zip(
            tensors, SOURCE_TENSORS, strict=True
        ):
            self.assertEqual(tensor.dtype, dtype)
            self.assertEqual(tensor.shape, shape)
            self.assertEqual(tensor.payload, value.tobytes())

    def test_source_mini_carries_a_byte_count_that_is_not_a_multiple_of_64(self):
        counts = [len(tensor.payload) for tensor in read_source_shard(SOURCE_MINI, standard_reader)]
        self.assertTrue(
            [count for count in counts if count % 64],
            msg="no tensor byte count leaves a gap",
        )
        self.assertIn(32, [count % 64 for count in counts])


class OutputLayoutTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.directory, ignore_errors=True)
        self.written = write_shard(
            SOURCE_MINI, self.directory / "out.safetensors", reader=standard_reader
        )

    def test_the_writer_reproduces_the_committed_valid_fixture(self):
        self.assertEqual(
            self.written.destination.read_bytes(), VALID_INDEXED.read_bytes()
        )

    def test_the_data_start_is_64b_aligned(self):
        self.assertEqual(self.written.layout.data_start % ALIGNMENT, 0)

    def test_no_virtual_padding_keys_are_emitted(self):
        self.assertEqual(self.written.padding_keys, ())
        self.assertEqual(self.written.layout.padding_entries, ())
        self.assertEqual(self.written.alignment_bytes, 0)

    def test_aligned_tensors_precede_tail_tensors(self):
        # s.c (64B) then s.a (96B) precede the non-16B tail tensors s.b, s.d, s.e.
        self.assertEqual(list(self.written.real_keys), ["s.c", "s.a", "s.b", "s.d", "s.e"])
        by_name = {e.name: e for e in self.written.layout.entries}
        self.assertEqual(self.written.layout.absolute_start(by_name["s.c"]) % ALIGNMENT, 0)
        self.assertEqual(self.written.layout.absolute_start(by_name["s.a"]) % WEIGHT_ALIGNMENT, 0)

    def test_real_keys_preserve_exact_source_set_and_bytes(self):
        source = [tensor.name for tensor in read_source_shard(SOURCE_MINI, standard_reader)]
        self.assertEqual(sorted(self.written.real_keys), sorted(source))
        self.assertEqual(self.written.layout.real_bytes, 181)

    def test_alignment_accounting_closes(self):
        layout_object = self.written.layout
        self.assertEqual(layout_object.real_bytes, layout_object.region_bytes)
        self.assertEqual(layout_object.alignment_bytes, 0)
        self.assertEqual(
            self.written.file_size,
            self.written.destination.stat().st_size,
        )


class ReaderTests(unittest.TestCase):
    def test_the_reader_accepts_the_produced_file_with_zero_virtual_keys(self):
        directory = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        produced = write_shard(
            SOURCE_MINI,
            directory / "produced.safetensors",
            reader=standard_reader,
        )
        tensors = read_all(produced.destination)
        self.assertEqual(sorted(tensors), sorted(produced.real_keys))
        self.assertFalse(any(k.startswith(PAD_PREFIX) for k in tensors))

    def test_the_reader_accepts_the_committed_valid_fixture(self):
        tensors = read_all(VALID_INDEXED)
        self.assertEqual(len(tensors), 5)
        self.assertFalse(any(key.startswith(PAD_PREFIX) for key in tensors))

    def test_every_real_tensor_keeps_its_exact_bytes(self):
        source = {
            tensor.name: (tensor.dtype, tensor.shape, tensor.payload)
            for tensor in read_source_shard(SOURCE_MINI, standard_reader)
        }
        tensors = read_all(VALID_INDEXED)
        self.assertEqual(sorted(tensors), sorted(source))
        for name, (dtype, shape, payload) in source.items():
            with self.subTest(tensor=name):
                read_dtype, value = tensors[name]
                self.assertEqual(value.tobytes(), payload)
                self.assertEqual(read_dtype, dtype)
                self.assertEqual(list(value.shape), list(shape))

    def test_the_reader_rejects_the_hole_fixture(self):
        with self.assertRaises(Exception) as caught:
            read_all(NEGATIVE_HOLE)
        self.assertIn("invalid offset", str(caught.exception))

    def test_the_reader_rejects_the_trailing_fixture(self):
        with self.assertRaises(Exception) as caught:
            read_all(NEGATIVE_TRAILING)
        self.assertIn("not fully covered", str(caught.exception))

    def test_the_negative_controls_are_the_valid_layout_plus_one_defect(self):
        valid = VALID_INDEXED.read_bytes()
        hole = NEGATIVE_HOLE.read_bytes()
        trailing = NEGATIVE_TRAILING.read_bytes()
        self.assertEqual(header_length_of(valid), header_length_of(hole))
        self.assertEqual(valid[8 + header_length_of(valid) :], hole[8 + header_length_of(hole) :])
        self.assertEqual(
            len(json.loads(valid[8 : 8 + header_length_of(valid)])),
            len(json.loads(hole[8 : 8 + header_length_of(hole)])) + 1,
        )
        self.assertEqual(len(trailing), len(valid) + TRAILING_BYTES)
        self.assertTrue(trailing.startswith(valid))


class NoIdentityTests(unittest.TestCase):
    def test_the_output_carries_no_host_or_run_identity(self):
        blob = VALID_INDEXED.read_bytes()
        probes = {
            "absolute source path": str(SOURCE_MINI).encode(),
            "absolute fixture directory": str(FIXTURE_DIR).encode(),
            "host name": socket.gethostname().encode(),
            "user name": (os.environ.get("USER") or "").encode(),
        }
        for label, probe in probes.items():
            with self.subTest(probe=label):
                if not probe:
                    self.skipTest(f"{label} is not known in this environment")
                self.assertNotIn(probe, blob)

    def test_the_header_carries_no_metadata_or_virtual_keys(self):
        document = json.loads(
            VALID_INDEXED.read_bytes()[8 : 8 + header_length_of(VALID_INDEXED.read_bytes())].decode("utf-8")
        )
        self.assertNotIn("__metadata__", document)
        self.assertTrue(all(key.startswith("s.") for key in document))


class WriteRejectionTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.directory, ignore_errors=True)

    def test_a_reserved_prefix_source_name_is_rejected_at_write_time(self):
        destination = self.directory / "never.safetensors"
        tensors = (
            SourceTensor(
                name=f"{PAD_PREFIX}000000",
                dtype="U8",
                shape=(8,),
                payload=b"\x00" * 8,
            ),
        )
        with self.assertRaises(ReservedPrefixError):
            write_shard(
                SOURCE_MINI, destination, tensors=tensors, reader=standard_reader
            )
        self.assertFalse(destination.exists())

    def test_an_unreadable_source_is_a_returned_error(self):
        broken = self.directory / "broken.safetensors"
        broken.write_bytes(b"not a safetensors file")
        with self.assertRaises(SourceReadError):
            read_source_shard(broken, standard_reader)

    def test_an_empty_source_is_rejected(self):
        empty = self.directory / "empty.safetensors"
        save_safetensors({}, empty)
        with self.assertRaises(WriteError):
            write_shard(empty, self.directory / "out.safetensors", reader=standard_reader)

    def test_a_missing_payload_is_rejected_rather_than_left_as_a_hole(self):
        planned = layout.plan_layout((TensorSpec("s.a", "U8", (8,), 8),))
        with self.assertRaises(WriteError) as caught:
            encode_shard(planned, {})
        self.assertIn("s.a", str(caught.exception))

    def test_a_payload_of_the_wrong_length_is_rejected(self):
        planned = layout.plan_layout((TensorSpec("s.a", "U8", (8,), 8),))
        with self.assertRaises(WriteError) as caught:
            encode_shard(planned, {"s.a": b"\x00" * 7})
        self.assertIn("7 bytes", str(caught.exception))

    def test_a_short_header_length_field_is_rejected(self):
        with self.assertRaises(WriteError):
            header_length_of(b"\x00\x00")


if __name__ == "__main__":
    unittest.main()
