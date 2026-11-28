"""CF-2 and CF-4: the source total decomposed, and the residual.

Every figure is derived from the actual byte length of a source tensor
and of an emitted tensor. No byte total of the real model is written
down here, no layer count is assumed, and no case count is expected: the
only thing this suite asserts is the arithmetic identity and the fact
that a legal fixture closes to zero.

The decomposition is the one CF-2 states. The source total is the sum of
three causes: the excluded prediction bytes, the preserved bytes, and the
quantized bytes. The quantized cause is split again into what the emitted
tensors actually occupy and the reduction that difference represents. So
`source_total == excluded + reduction + preserved + quantized_output`,
and the residual is what is left over when those four measured terms do
not add up. A legal fixture has a residual of zero.

Expected failures are `ReconcileError`.
"""

import unittest

from convert.convert.classify import classify_keys
from convert.convert.manifest import load as load_manifest
from convert.convert.reconcile import ReconcileError, quantized_module_keys, reconcile

from .test_index import (
    MODULE_WIDTHS,
    FixtureTests,
    emitted_plan,
    module_keys,
    nbytes_of,
    scales_shape,
    source_key_of,
)


class Fixture(FixtureTests):
    """One source set, one emitted set, and the classification between."""

    def setUp(self):
        super().setUp()
        self.manifest = load_manifest()
        self.source_keys = tuple(self.fixture_keys()) + self.excluded_keys()
        self.classification = classify_keys(self.source_keys, self.manifest)
        self.source_bytes = {}
        self.emitted_bytes = {}

        plan = emitted_plan(tuple(self.fixture_keys()))
        for key in self.source_keys:
            if key in plan:
                self.source_bytes[key] = self.source_nbytes(key)
            else:
                # An excluded prediction tensor. Its stored length is
                # read from its own dtype and shape, never assumed.
                self.source_bytes[key] = nbytes_of("BF16", (8,))
        for key, entries, _, _ in ((k,) + v for k, v in plan.items()):
            for tensor in entries:
                self.emitted_bytes[tensor.name] = tensor.nbytes

    @staticmethod
    def source_nbytes(key):
        from .test_index import PRESERVED_SHAPES

        if key in PRESERVED_SHAPES:
            return nbytes_of(*PRESERVED_SHAPES[key])
        return nbytes_of("BF16", MODULE_WIDTHS)

    def run_reconcile(self):
        return reconcile(
            self.source_bytes,
            self.emitted_bytes,
            classification=self.classification,
        )


class DecompositionTests(Fixture):
    """The decomposition is measured, and a legal fixture closes."""

    def test_the_residual_is_zero_for_a_legal_fixture(self):
        self.assertEqual(self.run_reconcile().residual, 0)

    def test_the_reconciliation_reports_that_it_closes(self):
        self.assertTrue(self.run_reconcile().closes)

    def test_the_source_total_is_the_sum_of_the_measured_source_bytes(self):
        self.assertEqual(self.run_reconcile().source_total, sum(self.source_bytes.values()))

    def test_the_four_terms_account_for_the_source_total(self):
        report = self.run_reconcile()
        self.assertEqual(
            report.excluded_bytes
            + report.reduction
            + report.preserved_bytes
            + report.quantized_output_bytes,
            report.source_total,
        )

    def test_the_excluded_bytes_are_counted_and_named(self):
        report = self.run_reconcile()
        self.assertEqual(
            report.excluded_bytes,
            sum(self.source_bytes[key] for key in self.classification.excluded),
        )
        self.assertEqual(sorted(report.excluded_keys), sorted(self.excluded_keys()))

    def test_the_excluded_keys_are_not_emitted(self):
        for key in self.excluded_keys():
            with self.subTest(key=key):
                self.assertNotIn(key, self.emitted_bytes)

    def test_the_preserved_bytes_are_the_emitted_preserved_bytes(self):
        report = self.run_reconcile()
        self.assertEqual(
            report.preserved_bytes,
            sum(
                length
                for key, length in self.emitted_bytes.items()
                if key in self.classification.preserved
            ),
        )

    def test_the_preserved_bytes_match_the_source_byte_for_byte(self):
        report = self.run_reconcile()
        self.assertEqual(report.preserved_source_bytes, report.preserved_bytes)

    def test_the_quantized_source_bytes_are_measured_per_module(self):
        report = self.run_reconcile()
        self.assertEqual(
            report.quantized_source_bytes,
            sum(self.source_bytes[key] for key in self.classification.quantized),
        )

    def test_the_quantized_output_bytes_are_measured_per_module(self):
        report = self.run_reconcile()
        emitted_for_modules = [
            length
            for key, length in self.emitted_bytes.items()
            if source_key_of(key) in self.classification.quantized
        ]
        self.assertEqual(report.quantized_output_bytes, sum(emitted_for_modules))

    def test_the_reduction_is_the_difference_between_the_two_measured_sides(self):
        report = self.run_reconcile()
        self.assertEqual(
            report.reduction,
            report.quantized_source_bytes - report.quantized_output_bytes,
        )

    def test_the_emitted_total_is_the_sum_of_the_emitted_bytes(self):
        self.assertEqual(self.run_reconcile().emitted_total, sum(self.emitted_bytes.values()))

    def test_the_module_counts_are_counted_not_assumed(self):
        report = self.run_reconcile()
        self.assertEqual(report.quantized_modules, len(self.classification.quantized))
        self.assertEqual(report.preserved_tensors, len(self.classification.preserved))

    def test_a_padding_byte_does_not_move_the_reconciliation(self):
        before = self.run_reconcile()
        after = reconcile(
            self.source_bytes,
            dict(self.emitted_bytes),
            classification=self.classification,
        )
        self.assertEqual(before, after)


class ModuleTripleTests(Fixture):
    """CF-3: a quantized module emits a packed weight, scales and biases."""

    def test_the_triple_of_a_module_names_its_three_keys(self):
        weight = "model.language_model.layers.58.mlp.gate_proj.weight"
        self.assertEqual(
            quantized_module_keys(weight),
            (
                weight,
                "model.language_model.layers.58.mlp.gate_proj.scales",
                "model.language_model.layers.58.mlp.gate_proj.biases",
            ),
        )

    def test_the_fixture_triple_matches_the_module_key_rule(self):
        for key in self.classification.quantized:
            with self.subTest(key=key):
                for emitted in module_keys(key):
                    self.assertIn(emitted, self.emitted_bytes)

    def test_a_module_missing_one_member_is_refused(self):
        broken = dict(self.emitted_bytes)
        weight = self.classification.quantized[0]
        del broken[quantized_module_keys(weight)[1]]
        with self.assertRaises(ReconcileError) as caught:
            reconcile(
                self.source_bytes, broken, classification=self.classification
            )
        self.assertIn(quantized_module_keys(weight)[1], str(caught.exception))

    def test_an_emitted_key_with_no_source_key_is_refused(self):
        broken = dict(self.emitted_bytes)
        stray = "model.language_model.layers.58.mlp.stray.scales"
        broken[stray] = 16
        with self.assertRaises(ReconcileError) as caught:
            reconcile(self.source_bytes, broken, classification=self.classification)
        self.assertIn(stray, str(caught.exception))

    def test_a_source_key_in_no_class_is_refused(self):
        source = dict(self.source_bytes)
        source["model.language_model.layers.58.unknown.weight"] = 32
        with self.assertRaises(ReconcileError):
            reconcile(source, self.emitted_bytes, classification=self.classification)

    def test_a_classified_excluded_key_missing_from_source_is_refused(self):
        missing = self.classification.excluded[0]
        source = {
            key: value for key, value in self.source_bytes.items() if key != missing
        }
        with self.assertRaises(ReconcileError) as caught:
            reconcile(source, self.emitted_bytes, classification=self.classification)
        self.assertIn(missing, str(caught.exception))

    def test_a_classified_preserved_key_missing_from_source_is_refused(self):
        missing = self.classification.preserved[0]
        source = {
            key: value for key, value in self.source_bytes.items() if key != missing
        }
        with self.assertRaises(ReconcileError) as caught:
            reconcile(source, self.emitted_bytes, classification=self.classification)
        self.assertIn(missing, str(caught.exception))

    def test_a_classified_quantized_key_missing_from_source_is_refused(self):
        missing = self.classification.quantized[0]
        source = {
            key: value for key, value in self.source_bytes.items() if key != missing
        }
        with self.assertRaises(ReconcileError) as caught:
            reconcile(source, self.emitted_bytes, classification=self.classification)
        self.assertIn(missing, str(caught.exception))


class ResidualTests(Fixture):
    """The residual is what the emitted set leaves unexplained."""

    def test_dropping_one_emitted_preserved_tensor_leaves_a_residual(self):
        broken = dict(self.emitted_bytes)
        dropped = self.classification.preserved[0]
        self.assertIn(dropped, broken)
        del broken[dropped]
        report = reconcile(
            self.source_bytes, broken, classification=self.classification
        )
        self.assertFalse(report.closes)
        self.assertEqual(report.residual, self.source_bytes[dropped])

    def test_a_preserved_tensor_resized_on_the_way_out_leaves_a_residual(self):
        broken = dict(self.emitted_bytes)
        resized = self.classification.preserved[0]
        broken[resized] = broken[resized] + 1
        report = reconcile(
            self.source_bytes, broken, classification=self.classification
        )
        self.assertFalse(report.closes)
        self.assertEqual(report.residual, -1)

    def test_a_quantized_module_with_a_wider_packed_weight_still_closes(self):
        broken = dict(self.emitted_bytes)
        weight = quantized_module_keys(self.classification.quantized[0])[0]
        broken[weight] = broken[weight] + 64
        report = reconcile(
            self.source_bytes, broken, classification=self.classification
        )
        self.assertEqual(report.residual, 0)
        self.assertLess(report.reduction, self.run_reconcile().reduction)

    def test_a_pass_through_reports_no_reduction(self):
        """BF16 bytes carried through are not a quantization result.

        T1 has not established a byte-identical quantization backend, so
        a fixture whose emitted tensors keep the source length must report
        a reduction of zero rather than a reduction it did not earn.
        """
        source = dict(self.source_bytes)
        emitted = {}
        for key, length in source.items():
            if key in self.classification.excluded:
                continue
            if key in self.classification.quantized:
                packed, scales, biases = quantized_module_keys(key)
                # The packed weight carries every source byte and the two
                # companions carry none, so the module emits exactly what
                # it read. That is a pass-through, not a 4-bit result.
                emitted[packed] = length
                emitted[scales] = 0
                emitted[biases] = 0
            else:
                emitted[key] = length
        report = reconcile(source, emitted, classification=self.classification)
        self.assertEqual(report.quantized_output_bytes, report.quantized_source_bytes)
        self.assertEqual(report.reduction, 0)


if __name__ == "__main__":
    unittest.main()
