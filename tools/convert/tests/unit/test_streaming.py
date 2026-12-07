"""The shard writer's resident size must not follow a tensor's row count.

Every case here drives `convert_shard` itself, the path a real conversion
takes, and instruments it twice. A recording stand-in replaces the
quantizer, so the sizes handed to the transform are observable; and the
source file's reads are measured at the file handle, so the bytes read at
one time are observable without trusting any helper the writer owns.

The quantizer stand-in is deterministic and row-local: a row's packed,
scale and bias bytes are a fold over that row's own bfloat16 values, so
scaling rows up or down, reordering them, or splitting them differently
changes the file. No numpy and no MLX are loaded; the product transform
is not exercised and its byte equivalence is not claimed here.

Expected failures are `unittest` assertions, `DriveError` and
`ReaderError`. Nothing here reads a real tensor, opens a device or
starts a model.
"""

import contextlib
import hashlib
import json
import unittest
from pathlib import Path
import tempfile
from unittest import mock

from convert.convert import drive
from convert.convert.drive import DriveError, ShardPlanEntry, convert_shard
from convert.convert.layout import TensorSpec, plan_layout
from convert.convert.reader import ReaderError, read_header

# One group per row and eight packed words per row keep the fixture's
# arithmetic readable while exercising the same code path the model takes.
COLS = 64
GROUP_SIZE = 64
BITS = 4

QUANTIZED_KEYS = ("lm_head.weight", "model.language_model.embed_tokens.weight")
VERBATIM_KEY = "model.language_model.layers.0.input_layernorm.weight"

# Row counts chosen so a two-row block leaves a remainder in one module
# and divides the other exactly.
LM_HEAD_ROWS = 7
EMBED_ROWS = 5

# The whole source tensor is this many bytes per key. The writer must
# never hold one key's worth in a single read or a single transform.
ROW_BYTES = COLS * 2
BLOCK_ROWS = 2
BLOCK_BYTES = BLOCK_ROWS * ROW_BYTES


def payload_for(rows: int, salt: int) -> bytes:
    """Deterministic bfloat16-looking bytes for one source tensor."""
    values = bytearray()
    for index in range(rows * COLS):
        low = (index * 7 + salt) & 0xFF
        high = ((index * 31 + salt * 3) ^ 0xA5) & 0xFF
        values += bytes((low, high))
    return bytes(values)


def build_source(path: Path, tensors) -> None:
    """Write one safetensors file holding exactly `tensors`."""
    header = {}
    offset = 0
    body = bytearray()
    for name, dtype, shape, payload in tensors:
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(payload)],
        }
        offset += len(payload)
        body += payload
    blob = json.dumps(header, separators=(",", ":")).encode("utf-8")
    blob += b" " * ((-(8 + len(blob))) % 64)
    path.write_bytes(len(blob).to_bytes(8, "little") + blob + bytes(body))


def fixture(tmp: Path, *, truncate: int = 0) -> Path:
    """Write the fixture source, optionally short by `truncate` bytes."""
    path = tmp / "model-00001-of-00002.safetensors"
    build_source(
        path,
        (
            (VERBATIM_KEY, "BF16", (64,), payload_for(1, 11)[:128]),
            (
                QUANTIZED_KEYS[0],
                "BF16",
                (LM_HEAD_ROWS, COLS),
                payload_for(LM_HEAD_ROWS, 1),
            ),
            (QUANTIZED_KEYS[1], "BF16", (EMBED_ROWS, COLS), payload_for(EMBED_ROWS, 2)),
        ),
    )
    if truncate:
        data = path.read_bytes()
        path.write_bytes(data[:-truncate])
    return path


def make_plan():
    """The emit plan the fixture's shard owns, in the drive's own order."""
    packed_words = (COLS // 8) * 4
    aux = (COLS // GROUP_SIZE) * 2
    plan = []
    for key, rows in (
        (QUANTIZED_KEYS[0], LM_HEAD_ROWS),
        (QUANTIZED_KEYS[1], EMBED_ROWS),
    ):
        base = key[: -len(".weight")]
        plan.append(
            ShardPlanEntry(
                TensorSpec(key, "U32", (rows, COLS // 8), rows * packed_words),
                key,
                "packed",
            )
        )
        for suffix in (".scales", ".biases"):
            plan.append(
                ShardPlanEntry(
                    TensorSpec(
                        base + suffix,
                        "BF16",
                        (rows, COLS // GROUP_SIZE),
                        rows * aux,
                    ),
                    key,
                    "scales" if suffix == ".scales" else "biases",
                )
            )
    plan.append(
        ShardPlanEntry(
            TensorSpec(VERBATIM_KEY, "BF16", (64,), 128), VERBATIM_KEY, "verbatim"
        )
    )
    return tuple(plan)


def row_local_quantizer(payload, shape, *, group_size, bits):
    """A deterministic, row-local stand-in for the product transform.

    A row's packed bytes, scale bytes and bias bytes each fold over that
    row's own values, so the output depends on which rows arrived in
    which block and on how wide those blocks were.
    """
    rows, cols = shape
    if bits != BITS or group_size != GROUP_SIZE:
        raise AssertionError("the fixture fixes 4-bit group 64")
    packed = bytearray()
    scales = bytearray()
    biases = bytearray()
    for row_index in range(rows):
        row = payload[row_index * cols * 2 : (row_index + 1) * cols * 2]
        if len(row) != cols * 2:
            raise AssertionError("a block must carry whole rows")
        row_packed = bytearray()
        for start in range(0, cols, group_size):
            block = row[start * 2 : (start + group_size) * 2]
            fold = 0
            for index in range(0, len(block), 2):
                fold ^= block[index] | (block[index + 1] << 8)
            scales += (fold & 0xFFFF).to_bytes(2, "little")
            biases += ((fold * 31 + 7) & 0xFFFF).to_bytes(2, "little")
        for start in range(0, cols, 8):
            block = row[start * 2 : (start + 8) * 2]
            fold = 0
            for index in range(0, 16, 2):
                fold ^= block[index] | (block[index + 1] << 8)
            row_packed += (fold & 0xFFFFFFFF).to_bytes(4, "little")
        packed += row_packed
    return bytes(packed), bytes(scales), bytes(biases)


class RecordingQuantizer:
    """The stand-in transform, recording the size of every block it saw."""

    def __init__(self):
        self.calls = []

    def __call__(self, payload, shape, *, group_size, bits):
        self.calls.append((len(payload), tuple(shape)))
        return row_local_quantizer(payload, shape, group_size=group_size, bits=bits)

    @property
    def largest(self) -> int:
        return max((length for length, _ in self.calls), default=0)

    @property
    def largest_rows(self) -> int:
        return max((shape[0] for _, shape in self.calls), default=0)


class ReadMeter:
    """Record every read taken from one source file, with its offset."""

    def __init__(self):
        self.reads = []
        self._real_open = Path.open
        self._targets = set()

    def watch(self, path: Path) -> None:
        self._targets.add(Path(path).resolve())

    @property
    def largest(self) -> int:
        return max((length for _, length in self.reads), default=0)

    def payload(self, data_start: int) -> "ReadMeter":
        """Keep only the reads taken from the data region.

        A header read is the file's own metadata and is not part of what
        the writer holds, so a payload bound is checked against the data
        region alone.
        """
        self.reads = [
            (offset, length)
            for offset, length in self.reads
            if offset >= data_start
        ]
        return self

    def covering(self, start: int, end: int, chunk_bytes: int) -> tuple[int, int]:
        """How many reads cover a byte range, and the largest of them."""
        hits = [
            length
            for offset, length in self.reads
            if offset < end and offset + length > start
        ]
        return len(hits), max(hits, default=0)

    def __enter__(self):
        meter = self

        def counting_open(self, *args, **kwargs):
            handle = meter._real_open(self, *args, **kwargs)
            if self.resolve() not in meter._targets:
                return handle
            real_read = handle.read
            real_readinto = handle.readinto

            def record(offset, chunk):
                meter.reads.append((offset, len(chunk)))

            def read(size=-1):
                offset = handle.tell()
                chunk = real_read(size)
                record(offset, chunk)
                return chunk

            def readinto(target):
                offset = handle.tell()
                written = real_readinto(target)
                meter.reads.append((offset, written or 0))
                return written

            handle.read = read
            handle.readinto = readinto
            return handle

        self._patch = mock.patch.object(Path, "open", counting_open)
        self._patch.start()
        return self

    def __exit__(self, *exc_info):
        self._patch.stop()
        return False


def run_drive(source: Path, destination: Path, quantizer, **kwargs):
    """Convert the fixture shard with the recorded stand-in transform.

    The transform is replaced under every name the writer may reach it
    by, so the instrument records what a writer hands the transform
    whether it calls one entry point or the other.
    """
    header = read_header(source)
    plan = make_plan()
    patches = [
        mock.patch(f"convert.convert.drive.{name}", quantizer)
        for name in ("quantize_block", "quantize_payload")
        if hasattr(drive, name)
    ]
    with contextlib.ExitStack() as stack:
        for patch in patches:
            stack.enter_context(patch)
        result = convert_shard(
            source,
            header,
            destination,
            plan,
            group_size=GROUP_SIZE,
            bits=BITS,
            **kwargs,
        )
    return result


def entry_bytes(path: Path, name: str) -> bytes:
    """Read one entry's bytes back out of a written file."""
    header = read_header(path)
    entry = header.entry(name)
    with path.open("rb") as handle:
        handle.seek(header.data_start + entry.relative_start)
        return handle.read(entry.nbytes)


class BoundedWriteTest(unittest.TestCase):
    """The writer holds one block, never one tensor."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def test_the_default_path_respects_the_declared_block_bound(self):
        # This case runs against the writer's own defaults, so it reads
        # the bound the product declares rather than one a test chose.
        # The fixture is smaller than one block, so the bound is not what
        # limits it here; the cases below shrink the bound until it is.
        source = fixture(self.tmp)
        destination = self.tmp / "model-q4.safetensors"
        quantizer = RecordingQuantizer()
        with ReadMeter() as meter:
            meter.watch(source)
            run_drive(source, destination, quantizer)
        meter.payload(read_header(source).data_start)

        self.assertTrue(quantizer.calls, "the transform was never called")
        self.assertLessEqual(quantizer.largest, drive.QUANTIZE_BLOCK_BYTES)
        self.assertLessEqual(meter.largest, drive.QUANTIZE_BLOCK_BYTES)
        # Every source byte still reached the transform exactly once.
        fed = sum(length for length, _ in quantizer.calls)
        self.assertEqual(fed, LM_HEAD_ROWS * ROW_BYTES + EMBED_ROWS * ROW_BYTES)

    def test_a_bound_below_the_tensor_replaces_whole_reads_with_blocks(self):
        # The same writer, with the bound brought under the tensor, must
        # read and transform the tensor a block at a time instead of
        # holding it whole. This is the case that fails against a writer
        # that has no block to hold.
        source = fixture(self.tmp)
        destination = self.tmp / "model-q4.safetensors"
        quantizer = RecordingQuantizer()
        with ReadMeter() as meter:
            meter.watch(source)
            run_drive(source, destination, quantizer, block_bytes=BLOCK_BYTES)
        meter.payload(read_header(source).data_start)
        self.assertLessEqual(quantizer.largest, BLOCK_BYTES)
        self.assertLessEqual(meter.largest, BLOCK_BYTES)
        self.assertLess(
            quantizer.largest,
            LM_HEAD_ROWS * ROW_BYTES,
            "one transform call carried a whole source tensor",
        )
        fed = sum(length for length, _ in quantizer.calls)
        self.assertEqual(fed, LM_HEAD_ROWS * ROW_BYTES + EMBED_ROWS * ROW_BYTES)

    def test_blocks_tile_the_rows_in_order_without_gap_or_overlap(self):
        source = fixture(self.tmp)
        destination = self.tmp / "model-q4.safetensors"
        quantizer = RecordingQuantizer()
        run_drive(
            source,
            destination,
            quantizer,
            block_bytes=BLOCK_ROWS * ROW_BYTES,
        )
        # Seven rows in blocks of two is 2 + 2 + 2 + 1, and five rows is
        # 2 + 2 + 1, so both the multi-block path and its remainder ran.
        self.assertEqual(
            [shape[0] for _, shape in quantizer.calls], [2, 2, 2, 1, 2, 2, 1]
        )
        self.assertLessEqual(quantizer.largest, BLOCK_BYTES)

    def test_a_tensor_smaller_than_one_block_is_read_whole(self):
        source = fixture(self.tmp)
        destination = self.tmp / "model-q4.safetensors"
        quantizer = RecordingQuantizer()
        run_drive(source, destination, quantizer, block_bytes=1 << 20)
        self.assertEqual([shape[0] for _, shape in quantizer.calls], [7, 5])
        self.assertEqual(quantizer.largest, LM_HEAD_ROWS * ROW_BYTES)

    def test_a_preserved_payload_is_copied_in_bounded_chunks(self):
        source = fixture(self.tmp)
        destination = self.tmp / "model-q4.safetensors"
        quantizer = RecordingQuantizer()
        header = read_header(source)
        verbatim = header.entry(VERBATIM_KEY)
        start = header.data_start + verbatim.relative_start
        with ReadMeter() as meter:
            meter.watch(source)
            run_drive(
                source,
                destination,
                quantizer,
                block_bytes=BLOCK_BYTES,
                copy_bytes=32,
            )
        # The preserved key is 128 bytes; copied in 32-byte chunks its
        # span is covered by four reads, none of them a whole payload.
        hits, largest = meter.covering(start, start + 128, 32)
        self.assertEqual(hits, 4)
        self.assertLessEqual(largest, 32)


class ContentTest(unittest.TestCase):
    """The streamed file is the file the whole-tensor path produced."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def test_the_written_file_has_the_planned_layout_and_real_bytes(self):
        source = fixture(self.tmp)
        destination = self.tmp / "model-q4.safetensors"
        run_drive(source, destination, RecordingQuantizer(), block_bytes=BLOCK_BYTES)
        layout = plan_layout(tuple(item.spec for item in make_plan()))
        # The file reaches the planned size, so no region was left short.
        self.assertEqual(destination.stat().st_size, layout.file_size)
        # Every byte of the data region belongs to a planned entry, so no
        # span of it is unwritten padding from the writer's point of view.
        self.assertEqual(
            sum(entry.nbytes for entry in layout.entries), layout.region_bytes
        )
        # Alignment padding is written where the layout puts it, and it is
        # the only region whose bytes the writer invents.
        for entry in layout.padding_entries:
            self.assertEqual(entry_bytes(destination, entry.name), bytes(entry.nbytes))

    def test_block_size_does_not_change_one_byte_of_the_output(self):
        source = fixture(self.tmp)
        whole = self.tmp / "whole.safetensors"
        split = self.tmp / "split.safetensors"
        run_drive(source, whole, RecordingQuantizer(), block_bytes=1 << 20)
        run_drive(source, split, RecordingQuantizer(), block_bytes=BLOCK_BYTES)
        self.assertEqual(whole.read_bytes(), split.read_bytes())

    def test_the_digest_of_the_reference_run_is_reproduced(self):
        # Recorded from the writer that quantized each tensor whole, so a
        # change to the emitted bytes cannot pass unnoticed.
        source = fixture(self.tmp)
        destination = self.tmp / "model-q4.safetensors"
        run_drive(source, destination, RecordingQuantizer(), block_bytes=BLOCK_BYTES)
        digest = hashlib.sha256(destination.read_bytes()).hexdigest()
        self.assertEqual(digest, GOLDEN_SHA256)

    def test_each_region_carries_its_own_rows(self):
        source = fixture(self.tmp)
        destination = self.tmp / "model-q4.safetensors"
        run_drive(source, destination, RecordingQuantizer(), block_bytes=BLOCK_BYTES)
        expected_packed, expected_scales, expected_biases = row_local_quantizer(
            payload_for(LM_HEAD_ROWS, 1),
            (LM_HEAD_ROWS, COLS),
            group_size=GROUP_SIZE,
            bits=BITS,
        )
        self.assertEqual(entry_bytes(destination, "lm_head.weight"), expected_packed)
        self.assertEqual(entry_bytes(destination, "lm_head.scales"), expected_scales)
        self.assertEqual(entry_bytes(destination, "lm_head.biases"), expected_biases)
        other_packed, _, _ = row_local_quantizer(
            payload_for(EMBED_ROWS, 2),
            (EMBED_ROWS, COLS),
            group_size=GROUP_SIZE,
            bits=BITS,
        )
        self.assertEqual(entry_bytes(destination, QUANTIZED_KEYS[1]), other_packed)

    def test_a_preserved_region_is_the_source_bytes_unchanged(self):
        source = fixture(self.tmp)
        destination = self.tmp / "model-q4.safetensors"
        run_drive(source, destination, RecordingQuantizer(), block_bytes=BLOCK_BYTES)
        self.assertEqual(
            entry_bytes(destination, VERBATIM_KEY), payload_for(1, 11)[:128]
        )


class RefusalTest(unittest.TestCase):
    """A short source is refused rather than padded or silently dropped."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def test_a_truncated_source_is_refused(self):
        source = fixture(self.tmp, truncate=64)
        destination = self.tmp / "model-q4.safetensors"
        with self.assertRaises(ReaderError):
            run_drive(
                source,
                destination,
                RecordingQuantizer(),
                block_bytes=BLOCK_BYTES,
            )

    def test_a_quantizer_returning_the_wrong_length_is_refused(self):
        source = fixture(self.tmp)
        destination = self.tmp / "model-q4.safetensors"

        def wrong_length(payload, shape, *, group_size, bits):
            packed, scales, biases = row_local_quantizer(
                payload, shape, group_size=group_size, bits=bits
            )
            return packed[:-4], scales, biases

        with self.assertRaises(DriveError):
            run_drive(source, destination, wrong_length, block_bytes=BLOCK_BYTES)

    def test_a_scale_region_of_the_wrong_length_is_refused(self):
        source = fixture(self.tmp)
        destination = self.tmp / "model-q4.safetensors"

        def wrong_scales(payload, shape, *, group_size, bits):
            packed, scales, biases = row_local_quantizer(
                payload, shape, group_size=group_size, bits=bits
            )
            return packed, scales + b"\x00", biases

        with self.assertRaises(DriveError):
            run_drive(source, destination, wrong_scales, block_bytes=BLOCK_BYTES)


# Recorded from the writer that quantized each tensor whole, before the
# writer streamed in row blocks. The streaming writer must reproduce it.
GOLDEN_SHA256 = "70c0c8ba4211d91903701a85b39260502a297c612d4a44accaa3d6df50c17d9c"


if __name__ == "__main__":
    unittest.main()
