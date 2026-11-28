"""CF-6 layout arithmetic: alignment, indexed padding and rejections.

These tests build layouts from synthetic tensor specs. They read no model
file, open no model directory and touch no device. The committed fixture
bytes are checked in `test_writer.py`.
"""

import unittest

from convert.convert import layout
from convert.convert.layout import (
    ALIGNMENT,
    PAD_DTYPE,
    PAD_PREFIX,
    HEADER_LENGTH_BYTES,
    LayoutError,
    TensorSpec,
    check_layout,
    padding_entry_lengths,
    plan_layout,
    serialize_header,
)


def spec(name, nbytes, dtype="U8", shape=None):
    return TensorSpec(
        name=name,
        dtype=dtype,
        shape=(nbytes,) if shape is None else shape,
        nbytes=nbytes,
    )


class DataStartTests(unittest.TestCase):
    def test_data_start_is_aligned_for_a_range_of_header_sizes(self):
        # Entry names of growing length push the header length through
        # every residue modulo 64, so the space count has to carry the
        # alignment for all of them.
        for length in range(1, 40):
            tensor = spec("t" * length, 8)
            planned = plan_layout((tensor,))
            self.assertEqual(
                planned.data_start % ALIGNMENT,
                0,
                msg=f"header of {len(planned.header_bytes)} bytes",
            )

    def test_header_padding_is_spaces_only(self):
        planned = plan_layout((spec("t.a", 8),))
        stripped = planned.header_bytes.rstrip(b" ")
        self.assertTrue(planned.header_bytes.endswith(b" " * 1))
        self.assertNotIn(b"\x00", planned.header_bytes)
        # The padding is whitespace, so the JSON still parses once the
        # trailing spaces are gone.
        self.assertIn(b'"t.a"', stripped)

    def test_header_padding_does_not_absorb_tensor_alignment(self):
        # Two tensor sets with identical data but different header
        # lengths get different data starts, and both still pad the
        # tensor the same way. Header length never enters the padding
        # arithmetic, or a long name would align a tensor by accident.
        short_name = "t.a"
        long_name = "t." + "x" * 120 + ".a"
        short = plan_layout((spec(short_name, 96),))
        long = plan_layout((spec(long_name, 96),))

        self.assertNotEqual(short.data_start, long.data_start)
        self.assertEqual(
            [entry.nbytes for entry in short.padding_entries],
            [entry.nbytes for entry in long.padding_entries],
        )
        self.assertEqual((32,), padding_entry_lengths((spec(short_name, 96),)))
        self.assertEqual((32,), padding_entry_lengths((spec(long_name, 96),)))

    def test_file_size_is_data_start_plus_region_bytes(self):
        planned = plan_layout((spec("t.a", 96), spec("t.b", 10)))
        self.assertEqual(
            planned.file_size, planned.data_start + planned.region_bytes
        )
        self.assertNotEqual(
            planned.absolute_end(planned.real_entries[-1]),
            planned.data_start,
        )


class AlignmentTests(unittest.TestCase):
    def test_every_real_tensor_starts_on_a_boundary(self):
        planned = plan_layout(
            (spec("t.a", 96), spec("t.b", 10), spec("t.c", 3), spec("t.d", 64))
        )
        check_layout(planned)
        for entry in planned.real_entries:
            self.assertEqual(planned.absolute_start(entry) % ALIGNMENT, 0)

    def test_boundary_byte_counts_pad_by_exactly_the_gap(self):
        cases = (
            (0, ()),
            (1, (63,)),
            (63, (1,)),
            (64, ()),
            (65, (63,)),
            (96, (32,)),
            (128, ()),
        )
        for nbytes, expected in cases:
            with self.subTest(nbytes=nbytes):
                planned = plan_layout((spec("t.a", nbytes),))
                self.assertEqual(
                    [entry.nbytes for entry in planned.padding_entries],
                    list(expected),
                )

    def test_a_32_byte_gap_is_the_measured_shape(self):
        # CF-6 records that every offending size in the measured artifact
        # leaves exactly 32 bytes short. The fixture keeps that shape.
        self.assertEqual((32,), padding_entry_lengths((spec("t.a", 96),)))

    def test_padding_start_misalignment_is_accepted(self):
        planned = plan_layout((spec("t.a", 96), spec("t.b", 10), spec("t.e", 8)))
        check_layout(planned)
        starts = {
            planned.absolute_start(entry) % ALIGNMENT
            for entry in planned.padding_entries
        }
        # A padding entry begins where the previous real tensor ended,
        # so its start is misaligned by construction. Requiring an
        # aligned padding start would reject this layout.
        self.assertIn(32, starts)
        self.assertIn(10, starts)
        self.assertIn(8, starts)
        self.assertTrue(starts - {0, 32})

    def test_padding_ends_on_a_boundary(self):
        planned = plan_layout((spec("t.a", 96), spec("t.b", 10)))
        for entry in planned.padding_entries:
            self.assertEqual(planned.absolute_end(entry) % ALIGNMENT, 0)

    def test_tail_padding_has_no_exception(self):
        planned = plan_layout((spec("t.a", 64), spec("t.b", 96)))
        self.assertEqual(
            [entry.name for entry in planned.real_entries], ["t.a", "t.b"]
        )
        self.assertEqual(len(planned.padding_entries), 1)
        tail = planned.padding_entries[0]
        self.assertEqual(tail.name, planned.padding_name(0))
        self.assertEqual(tail.relative_end, planned.region_bytes)

    def test_a_fully_aligned_tensor_set_emits_no_padding(self):
        planned = plan_layout((spec("t.a", 64), spec("t.b", 128)))
        self.assertEqual((), planned.padding_entries)
        self.assertEqual(192, planned.region_bytes)


class PaddingEntryTests(unittest.TestCase):
    def test_names_are_the_prefix_and_a_zero_padded_sequence(self):
        planned = plan_layout(
            (spec("t.a", 10), spec("t.b", 10), spec("t.c", 10), spec("t.d", 10))
        )
        names = [entry.name for entry in planned.padding_entries]
        self.assertEqual(
            [
                f"{PAD_PREFIX}000000",
                f"{PAD_PREFIX}000001",
                f"{PAD_PREFIX}000002",
                f"{PAD_PREFIX}000003",
            ],
            names,
        )
        for name in names:
            self.assertEqual(len(name), len(PAD_PREFIX) + layout.PAD_SEQUENCE_WIDTH)

    def test_sequence_is_per_file(self):
        first = plan_layout((spec("t.a", 10), spec("t.b", 10)))
        second = plan_layout((spec("t.a", 10), spec("t.b", 10)))
        self.assertEqual(
            [entry.name for entry in first.padding_entries],
            [entry.name for entry in second.padding_entries],
        )

    def test_entries_are_one_dimensional_8_bit_unsigned(self):
        # The first tensor starts at the data start, which is already
        # aligned, so the gap belongs to the second one.
        planned = plan_layout((spec("t.a", 64), spec("t.b", 10)))
        entry = planned.padding_entries[0]
        self.assertEqual(entry.name, planned.padding_name(0))
        self.assertEqual(entry.dtype, PAD_DTYPE)
        self.assertEqual(entry.shape, (54,))
        self.assertEqual(entry.shape[0], entry.nbytes)

    def test_header_value_carries_relative_offsets(self):
        planned = plan_layout((spec("t.a", 96), spec("t.b", 10)))
        value = planned.real_entries[1].header_value()
        self.assertEqual(value["data_offsets"][0] % ALIGNMENT, 0)
        self.assertEqual(
            value["data_offsets"][1] - value["data_offsets"][0], 10
        )


class RejectionTests(unittest.TestCase):
    def test_reserved_prefix_source_name_is_rejected(self):
        for name in (f"{PAD_PREFIX}000000", f"{PAD_PREFIX}anything", PAD_PREFIX):
            with self.subTest(name=name):
                with self.assertRaises(LayoutError) as caught:
                    plan_layout((spec(name, 8),))
                self.assertIn(PAD_PREFIX, str(caught.exception))

    def test_reserved_prefix_name_is_rejected_next_to_real_names(self):
        with self.assertRaises(LayoutError):
            plan_layout((spec("t.a", 8), spec(f"{PAD_PREFIX}000009", 8)))

    def test_malformed_tensors_are_rejected(self):
        cases = {
            "no name": TensorSpec(name="", dtype="U8", shape=(1,), nbytes=1),
            "no dtype": TensorSpec(name="t.a", dtype="", shape=(1,), nbytes=1),
            "shape not a tuple": TensorSpec(
                name="t.a", dtype="U8", shape=[1], nbytes=1  # noqa: RUF012
            ),
            "negative dimension": TensorSpec(
                name="t.a", dtype="U8", shape=(-1,), nbytes=1
            ),
            "dimension not an int": TensorSpec(
                name="t.a", dtype="U8", shape=("2",), nbytes=1
            ),
            "bool dimension": TensorSpec(
                name="t.a", dtype="U8", shape=(True,), nbytes=1
            ),
            "negative bytes": TensorSpec(
                name="t.a", dtype="U8", shape=(), nbytes=-8
            ),
            "bool bytes": TensorSpec(
                name="t.a", dtype="U8", shape=(), nbytes=True
            ),
            "not a spec": ("t.a", "U8", (1,), 1),
        }
        for label, tensor in cases.items():
            with self.subTest(label):
                with self.assertRaises(LayoutError):
                    plan_layout((tensor,))

    def test_duplicate_names_are_rejected(self):
        # A duplicate would collapse into one header entry while the data
        # region still held both tensors' bytes, leaving an unindexed span.
        with self.assertRaises(LayoutError) as caught:
            plan_layout((spec("t.a", 8), spec("t.a", 8)))
        self.assertIn("more than once", str(caught.exception))

    def test_empty_tensor_set_is_allowed_and_holds_nothing(self):
        planned = plan_layout(())
        self.assertEqual(0, planned.region_bytes)
        self.assertEqual(0, planned.real_bytes)
        self.assertEqual(b"{}", planned.header_bytes.rstrip(b" "))
        self.assertEqual(0, planned.data_start % ALIGNMENT)

    def test_serialize_header_pads_with_spaces_to_the_data_start(self):
        planned = plan_layout((spec("t.a", 8),))
        header = serialize_header(planned.entries)
        self.assertEqual(
            (HEADER_LENGTH_BYTES + len(header)) % ALIGNMENT, 0
        )


class CheckLayoutRejectionTests(unittest.TestCase):
    """The gate must reject an input it is meant to reject."""

    def _broken(self, replace):
        planned = plan_layout((spec("t.a", 96), spec("t.b", 10), spec("t.c", 64)))
        entries = [
            replace(entry) if replace is not None else entry
            for entry in planned.entries
        ]
        return layout.ShardLayout(
            header_bytes=planned.header_bytes, entries=tuple(entries)
        )

    def test_a_misaligned_real_start_is_rejected(self):
        shifted = self._broken(
            lambda entry: entry
            if not entry.is_padding and entry.name == "t.b"
            else entry
        )
        # Shift one real entry by a single byte and leave the gap behind.
        broken = layout.ShardLayout(
            header_bytes=shifted.header_bytes,
            entries=tuple(
                layout.LayoutEntry(
                    name=entry.name,
                    dtype=entry.dtype,
                    shape=entry.shape,
                    nbytes=entry.nbytes,
                    relative_start=entry.relative_start + (1 if entry.name == "t.b" else 0),
                    is_padding=entry.is_padding,
                )
                for entry in shifted.entries
            ),
        )
        with self.assertRaises(LayoutError) as caught:
            check_layout(broken)
        self.assertIn("t.b", str(caught.exception))

    def test_a_gap_is_rejected_as_non_contiguous(self):
        broken = layout.ShardLayout(
            header_bytes=self._broken(None).header_bytes,
            entries=tuple(
                layout.LayoutEntry(
                    name=entry.name,
                    dtype=entry.dtype,
                    shape=entry.shape,
                    nbytes=entry.nbytes,
                    relative_start=entry.relative_start + 32,
                    is_padding=entry.is_padding,
                )
                for entry in self._broken(None).entries
            ),
        )
        with self.assertRaises(LayoutError) as caught:
            check_layout(broken)
        self.assertIn("starts at", str(caught.exception))

    def test_a_padding_entry_that_is_not_8_bit_is_rejected(self):
        def swap(entry):
            if not entry.is_padding:
                return entry
            return layout.LayoutEntry(
                name=entry.name,
                dtype="I32",
                shape=entry.shape,
                nbytes=entry.nbytes,
                relative_start=entry.relative_start,
                is_padding=True,
            )

        with self.assertRaises(LayoutError) as caught:
            check_layout(self._broken(swap))
        self.assertIn(PAD_DTYPE, str(caught.exception))

    def test_a_padding_entry_with_two_dimensions_is_rejected(self):
        def reshape(entry):
            if not entry.is_padding:
                return entry
            return layout.LayoutEntry(
                name=entry.name,
                dtype=PAD_DTYPE,
                shape=(1, entry.nbytes),
                nbytes=entry.nbytes,
                relative_start=entry.relative_start,
                is_padding=True,
            )

        with self.assertRaises(LayoutError):
            check_layout(self._broken(reshape))

    def test_a_padding_end_off_the_boundary_is_rejected(self):
        def shorten(entry):
            if not entry.is_padding:
                return entry
            return layout.LayoutEntry(
                name=entry.name,
                dtype=PAD_DTYPE,
                shape=(entry.nbytes - 1,),
                nbytes=entry.nbytes - 1,
                relative_start=entry.relative_start,
                is_padding=True,
            )

        with self.assertRaises(LayoutError):
            check_layout(self._broken(shorten))

    def test_the_planned_layout_passes_its_own_gate(self):
        planned = plan_layout((spec("t.a", 96), spec("t.b", 10), spec("t.c", 64)))
        check_layout(planned)


if __name__ == "__main__":
    unittest.main()
