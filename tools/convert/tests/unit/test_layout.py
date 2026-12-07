"""Pure MLX 64B-header-aligned layout arithmetic, tensor ordering, and rejections.

These tests build layouts from synthetic tensor specs. They read no model
file, open no model directory and touch no device. The committed fixture
bytes are checked in `test_writer.py`.
"""

import unittest

from convert.convert import layout
from convert.convert.layout import (
    ALIGNMENT,
    HEADER_LENGTH_BYTES,
    PAD_DTYPE,
    PAD_PREFIX,
    WEIGHT_ALIGNMENT,
    LayoutError,
    TensorSpec,
    check_layout,
    order_tensors,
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
        for length in range(1, 70):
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
        self.assertTrue(planned.header_bytes.endswith(b" "))
        self.assertNotIn(b"\x00", planned.header_bytes)
        self.assertIn(b'"t.a"', stripped)

    def test_no_virtual_genie_align_padding_entries_are_emitted(self):
        short_name = "t.a"
        long_name = "t." + "x" * 120 + ".a"
        short = plan_layout((spec(short_name, 96),))
        long = plan_layout((spec(long_name, 96),))

        self.assertNotEqual(short.data_start, long.data_start)
        self.assertEqual(short.padding_entries, ())
        self.assertEqual(long.padding_entries, ())
        self.assertEqual((), padding_entry_lengths((spec(short_name, 96),)))
        self.assertEqual((), padding_entry_lengths((spec(long_name, 96),)))
        for entry in short.entries + long.entries:
            self.assertFalse(entry.name.startswith(PAD_PREFIX))

    def test_file_size_is_data_start_plus_real_bytes(self):
        planned = plan_layout((spec("t.a", 96), spec("t.b", 10)))
        self.assertEqual(planned.region_bytes, 106)
        self.assertEqual(planned.real_bytes, 106)
        self.assertEqual(planned.alignment_bytes, 0)
        self.assertEqual(planned.file_size, planned.data_start + planned.region_bytes)


class AlignmentAndOrderingTests(unittest.TestCase):
    def test_multi_d_weights_precede_small_1d_tails_and_stay_16b_aligned(self):
        # Mix small 1D non-16B tail tensors ahead of 2D/3D GPU weight matrices.
        tensors = (
            spec("a.tiny_bias", 10, dtype="BF16", shape=(5,)),
            spec("b.q4_weight", 256, dtype="U32", shape=(8, 8)),
            spec("c.odd_u8", 3, dtype="U8", shape=(3,)),
            spec("d.bf16_mat", 96, dtype="BF16", shape=(6, 8)),
            spec("e.norm_1d", 128, dtype="BF16", shape=(64,)),
            spec("f.q4_scales", 16, dtype="BF16", shape=(8, 1)),
            spec("g.q4_biases", 16, dtype="BF16", shape=(8, 1)),
        )
        planned = plan_layout(tensors)
        check_layout(planned)

        self.assertEqual(planned.padding_entries, ())
        names = [e.name for e in planned.entries]
        # Tier 0 (multi-D % 64): b.q4_weight (256)
        # Tier 1 (multi-D % 16): d.bf16_mat (96), f.q4_scales (16), g.q4_biases (16)
        # Tier 3 (1D % 64): e.norm_1d (128)
        # Tier 5 (1D non-16B): a.tiny_bias (10), c.odd_u8 (3)
        self.assertEqual(
            names,
            [
                "b.q4_weight",
                "d.bf16_mat",
                "f.q4_scales",
                "g.q4_biases",
                "e.norm_1d",
                "a.tiny_bias",
                "c.odd_u8",
            ],
        )
        by_name = {e.name: e for e in planned.entries}
        self.assertEqual(planned.absolute_start(by_name["b.q4_weight"]) % ALIGNMENT, 0)
        for weight_name in ("b.q4_weight", "d.bf16_mat", "f.q4_scales", "g.q4_biases"):
            self.assertEqual(
                planned.absolute_start(by_name[weight_name]) % WEIGHT_ALIGNMENT, 0
            )
        self.assertEqual(planned.absolute_start(by_name["e.norm_1d"]) % WEIGHT_ALIGNMENT, 0)

    def test_order_tensors_keeps_packed_weight_before_scales_and_biases(self):
        tensors = (
            spec("m.weight", 40, dtype="U32", shape=(1, 10)),
            spec("m.scales", 2, dtype="BF16", shape=(1, 1)),
            spec("m.biases", 2, dtype="BF16", shape=(1, 1)),
        )
        ordered = order_tensors(tensors)
        self.assertEqual([t.name for t in ordered], ["m.weight", "m.scales", "m.biases"])
        planned = plan_layout(tensors)
        check_layout(planned)
        self.assertEqual(planned.absolute_start(planned.entries[0]) % WEIGHT_ALIGNMENT, 0)

    def test_contiguous_relative_offsets_without_gaps(self):
        planned = plan_layout((spec("t.a", 96), spec("t.b", 10)))
        self.assertEqual(planned.entries[0].header_value()["data_offsets"], [0, 96])
        self.assertEqual(planned.entries[1].header_value()["data_offsets"], [96, 106])

    def test_a_fully_aligned_tensor_set_emits_no_padding(self):
        planned = plan_layout((spec("t.a", 64), spec("t.b", 128)))
        self.assertEqual((), planned.padding_entries)
        self.assertEqual(192, planned.region_bytes)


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
        self.assertEqual((HEADER_LENGTH_BYTES + len(header)) % ALIGNMENT, 0)


class CheckLayoutRejectionTests(unittest.TestCase):
    """The gate must reject any input violating the pure MLX layout rules."""

    def test_a_misaligned_weight_start_is_rejected(self):
        # Put a 10-byte 1D tensor before a 2D U32 weight so the weight starts at +10.
        entries = (
            layout.LayoutEntry("t.bias", "BF16", (5,), 10, 0, False),
            layout.LayoutEntry("t.w", "U32", (4, 8), 128, 10, False),
        )
        broken = layout.ShardLayout(
            header_bytes=serialize_header(entries), entries=entries
        )
        with self.assertRaises(LayoutError) as caught:
            check_layout(broken)
        self.assertIn("t.w", str(caught.exception))

    def test_a_gap_is_rejected_as_non_contiguous(self):
        planned = plan_layout((spec("t.a", 64), spec("t.b", 10)))
        broken = layout.ShardLayout(
            header_bytes=planned.header_bytes,
            entries=tuple(
                layout.LayoutEntry(
                    name=entry.name,
                    dtype=entry.dtype,
                    shape=entry.shape,
                    nbytes=entry.nbytes,
                    relative_start=entry.relative_start + 32,
                    is_padding=False,
                )
                for entry in planned.entries
            ),
        )
        with self.assertRaises(LayoutError) as caught:
            check_layout(broken)
        self.assertIn("starts at", str(caught.exception))

    def test_virtual_padding_entries_are_rejected(self):
        entries = (
            layout.LayoutEntry("t.a", "BF16", (8, 8), 128, 0, False),
            layout.LayoutEntry(f"{PAD_PREFIX}000000", PAD_DTYPE, (64,), 64, 128, True),
        )
        broken = layout.ShardLayout(
            header_bytes=serialize_header(entries), entries=entries
        )
        with self.assertRaises(LayoutError) as caught:
            check_layout(broken)
        self.assertIn(PAD_PREFIX, str(caught.exception))

    def test_the_planned_layout_passes_its_own_gate(self):
        planned = plan_layout(
            (
                spec("t.bias", 10, dtype="BF16", shape=(5,)),
                spec("t.w", 256, dtype="U32", shape=(8, 8)),
                spec("t.norm", 64, dtype="BF16", shape=(32,)),
            )
        )
        check_layout(planned)


if __name__ == "__main__":
    unittest.main()
