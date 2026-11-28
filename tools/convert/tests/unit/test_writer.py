"""Shard writing, the committed fixtures and the standard reader.

`tools/convert/fixtures/writer/` holds four files this task generates
itself: a minimal synthetic source shard, the valid indexed-padding
layout, and two negative controls. None is copied from a model
directory, and none carries model tensor payload. The layout fixtures
under `fixtures/layout/` are a different set with a different purpose and
this task does not create them.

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
from convert.convert.layout import PAD_PREFIX, TensorSpec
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

# The fixture tensor set. The shapes are chosen for the layout, not for
# any model: `s.a` is 96 bytes and leaves exactly 32 bytes short, `s.b` and
# `s.e` leave padding starts at remainders 10 and 8, and `s.e` is last so
# the tail padding entry has no exception.
SOURCE_TENSORS = (
    ("s.a", "F32", (24,), np.arange(24, dtype=np.float32)),
    ("s.b", "F16", (5,), np.arange(5, dtype=np.float16)),
    ("s.c", "F32", (16,), np.arange(100, 116, dtype=np.float32)),
    ("s.d", "U8", (3,), np.arange(3, dtype=np.uint8)),
    ("s.e", "F16", (4,), np.arange(7, 11, dtype=np.float16)),
)

TRAILING_BYTES = 128
TRAILING_FILL = 0x5A

# The installed standard reader, imported here rather than in the package
# so that importing the converter loads no native runtime. T3 requires
# this reader, on the numpy framework and the CPU.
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
    """Write the valid indexed-padding layout from the source shard."""
    return write_shard(source, destination, reader=standard_reader)


def build_negative_hole(shard_bytes, drop=0):
    """Return `shard_bytes` with one padding entry removed from the header.

    The data bytes are untouched and the header keeps its length, so the
    region now holds a 32-byte gap that no entry indexes. This is a
    deliberately invalid file and is built only for the negative control.
    """
    length = header_length_of(shard_bytes)
    header = shard_bytes[8 : 8 + length]
    data = shard_bytes[8 + length :]

    document = json.loads(header.decode("utf-8"))
    padding_keys = [key for key in document if key.startswith(PAD_PREFIX)]
    del document[padding_keys[drop]]

    stripped = json.dumps(document, separators=(",", ":")).encode("utf-8")
    spaces = length - len(stripped)
    if spaces < 0:
        raise AssertionError("the reduced header no longer fits its length")
    return struct.pack("<Q", length) + stripped + b" " * spaces + data


def build_negative_trailing(shard_bytes, extra=TRAILING_BYTES):
    """Return `shard_bytes` plus unindexed trailing bytes.

    The bytes are non-zero, so they cannot pass for indexed padding. This
    is a deliberately invalid file and is built only for the negative
    control.
    """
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
    """Return every tensor the installed reader reports, padding included."""
    from safetensors.numpy import safe_open

    with safe_open(str(path), framework=FRAMEWORK, device=DEVICE) as handle:
        return {
            key: (handle.get_slice(key).get_dtype(), handle.get_tensor(key))
            for key in handle.keys()
        }


def _padding_keys(tensors):
    return [key for key in tensors if key.startswith(PAD_PREFIX)]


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

    def test_the_data_start_is_aligned(self):
        self.assertEqual(self.written.layout.data_start % 64, 0)

    def test_every_real_tensor_starts_on_a_boundary(self):
        for entry in self.written.layout.real_entries:
            self.assertEqual(self.written.layout.absolute_start(entry) % 64, 0)

    def test_a_real_tensor_needs_32_bytes_of_padding(self):
        gaps = [entry.nbytes for entry in self.written.layout.padding_entries]
        self.assertIn(32, gaps)

    def test_a_padding_start_is_neither_zero_nor_32(self):
        remainders = {
            self.written.layout.absolute_start(entry) % 64
            for entry in self.written.layout.padding_entries
        }
        self.assertTrue(remainders - {0, 32})

    def test_the_tail_padding_entry_exists(self):
        last_real = self.written.layout.real_entries[-1]
        tail = self.written.layout.padding_entries[-1]
        self.assertEqual(
            self.written.layout.absolute_start(tail),
            self.written.layout.absolute_end(last_real),
        )
        self.assertEqual(tail.relative_end, self.written.layout.region_bytes)

    def test_real_keys_are_the_source_keys_unchanged(self):
        source = [tensor.name for tensor in read_source_shard(SOURCE_MINI, standard_reader)]
        self.assertEqual(list(self.written.real_keys), source)
        self.assertEqual(self.written.layout.real_bytes, 181)

    def test_alignment_accounting_closes(self):
        layout_object = self.written.layout
        self.assertEqual(
            layout_object.real_bytes + layout_object.alignment_bytes,
            layout_object.region_bytes,
        )
        self.assertEqual(
            self.written.file_size,
            self.written.destination.stat().st_size,
        )


class ReaderTests(unittest.TestCase):
    def test_the_reader_accepts_the_produced_file(self):
        directory = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        produced = write_shard(
            SOURCE_MINI,
            directory / "produced.safetensors",
            reader=standard_reader,
        )
        tensors = read_all(produced.destination)
        # Every key, padding entries included.
        self.assertEqual(
            sorted(tensors),
            sorted([*produced.real_keys, *produced.padding_keys]),
        )

    def test_the_reader_accepts_the_committed_valid_fixture(self):
        tensors = read_all(VALID_INDEXED)
        self.assertEqual(len(tensors), 9)
        padding = [key for key in tensors if key.startswith(PAD_PREFIX)]
        self.assertEqual(len(padding), 4)

    def test_every_real_tensor_keeps_its_exact_bytes(self):
        source = {
            tensor.name: (tensor.dtype, tensor.shape, tensor.payload)
            for tensor in read_source_shard(SOURCE_MINI, standard_reader)
        }
        tensors = read_all(VALID_INDEXED)
        self.assertEqual(sorted(tensors), sorted([*source, *_padding_keys(tensors)]))
        for name, (dtype, shape, payload) in source.items():
            with self.subTest(tensor=name):
                read_dtype, value = tensors[name]
                # Full contents, not a shape or a summary.
                self.assertEqual(value.tobytes(), payload)
                self.assertEqual(read_dtype, dtype)
                self.assertEqual(list(value.shape), list(shape))

    def test_padding_entries_are_zeroed_8_bit_of_the_declared_length(self):
        tensors = read_all(VALID_INDEXED)
        for key in sorted(key for key in tensors if key.startswith(PAD_PREFIX)):
            with self.subTest(padding=key):
                dtype, value = tensors[key]
                self.assertEqual(dtype, "U8")
                self.assertEqual(value.ndim, 1)
                self.assertEqual(value.shape[0], value.size)
                self.assertEqual(int(np.abs(value).sum()), 0)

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
        # Same header length, same data, one header entry fewer.
        self.assertEqual(header_length_of(valid), header_length_of(hole))
        self.assertEqual(valid[8 + header_length_of(valid) :], hole[8 + header_length_of(hole) :])
        self.assertEqual(
            len(json.loads(valid[8 : 8 + header_length_of(valid)])),
            len(json.loads(hole[8 : 8 + header_length_of(hole)])) + 1,
        )
        # Trailing is the valid layout plus unindexed bytes.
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

    def test_the_header_carries_no_metadata_object(self):
        document = json.loads(
            VALID_INDEXED.read_bytes()[8 : 8 + header_length_of(VALID_INDEXED.read_bytes())].decode("utf-8")
        )
        self.assertNotIn("__metadata__", document)
        self.assertTrue(
            all(key.startswith(PAD_PREFIX) or key.startswith("s.") for key in document)
        )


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
