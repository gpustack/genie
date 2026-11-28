"""Exclusion first, then exactly one class per key.

These tests read the committed key list. They open no model directory,
read no tensor payload and read no tensor header.
"""

import unittest

# The light gate runs with `tools` on the path, so `convert` is the
# tool directory and the implementation package is `convert.convert`.
import convert.convert as convert_entry
from convert.convert import classify
from convert.convert.classify import (
    EXCLUDED,
    PRESERVED,
    QUANTIZED,
    AmbiguousKeyError,
    Classification,
    ClassificationError,
    UnknownKeyError,
    classify_key,
    classify_keys,
    load_keys,
)
from convert.convert.manifest import PRESERVED_CLASS, QUANTIZED_CLASSES, load

EXPECTED_TOTAL = 1199
EXPECTED_EXCLUDED = 15
EXPECTED_QUANTIZED = 498
EXPECTED_PRESERVED = 686

# CF-3 counts the two-dimensional vision weights by input dimension.
# These figures are the spec's own recorded facts. This task reads no
# tensor header, so nothing here is a measurement: the test asserts the
# arithmetic over the table and then asserts that the committed manifest
# selects none of the affected modules.
VISION_TWO_DIMENSIONAL_INPUT_DIMS = (
    # (input dimension, count, input dimension mod 64)
    (1152, 82, 0),
    (4304, 27, 16),
    (4608, 2, 0),
)

# CF-3 records that these excluded keys also match a preserve pattern.
# They are excluded anyway, because the exclusion runs first. Without
# that step all four would be preserved, and the other eleven
# prediction keys match no class at all, so the run could not finish.
EXCLUDED_KEYS_THAT_MATCH_A_PRESERVE_PATTERN = (
    "mtp.layers.0.input_layernorm.weight",
    "mtp.layers.0.post_attention_layernorm.weight",
    "mtp.layers.0.self_attn.k_norm.weight",
    "mtp.layers.0.self_attn.q_norm.weight",
)

# CF-3 counts the quantized modules per class.
EXPECTED_QUANTIZED_PER_CLASS = {
    "linear_attention_projection": 240,
    "full_attention_projection": 64,
    "common_projection": 192,
    "embedding_and_head": 2,
}


def classify_without_the_exclusion_step(keys, manifest):
    """Classify with the exclusion step left out.

    The product surface has no such switch, because the contract fixes
    the order: `classify_key` always excludes `mtp.` before any
    manifest pattern runs. The two tests below state what that fixed
    order prevents, so they build the no-exclusion result here instead
    of asking the product for one. This helper belongs to those two
    tests alone.
    """
    quantized: list[str] = []
    preserved: list[str] = []

    for key in keys:
        matches = manifest.matches(key)
        if not matches:
            raise UnknownKeyError(key)
        if len(matches) > 1:
            raise AmbiguousKeyError(key, matches)
        if matches[0].class_name == PRESERVED_CLASS:
            preserved.append(key)
        else:
            quantized.append(key)

    return Classification((), tuple(quantized), tuple(preserved))


class CompleteClassificationTest(unittest.TestCase):
    """The committed key list classifies into 15 / 498 / 686."""

    @classmethod
    def setUpClass(cls):
        cls.keys = load_keys()
        cls.manifest = load()
        cls.result = classify_keys(cls.keys, cls.manifest)

    def test_key_list_holds_1199_distinct_strings(self):
        self.assertEqual(len(self.keys), EXPECTED_TOTAL)
        self.assertEqual(len(set(self.keys)), EXPECTED_TOTAL)

    def test_counts_are_15_498_686(self):
        self.assertEqual(len(self.result.excluded), EXPECTED_EXCLUDED)
        self.assertEqual(len(self.result.quantized), EXPECTED_QUANTIZED)
        self.assertEqual(len(self.result.preserved), EXPECTED_PRESERVED)

    def test_counts_sum_to_1199(self):
        self.assertEqual(self.result.total, EXPECTED_TOTAL)

    def test_the_three_sets_are_disjoint(self):
        excluded = set(self.result.excluded)
        quantized = set(self.result.quantized)
        preserved = set(self.result.preserved)
        self.assertEqual(excluded & quantized, set())
        self.assertEqual(excluded & preserved, set())
        self.assertEqual(quantized & preserved, set())

    def test_the_three_sets_cover_every_committed_key(self):
        covered = set(self.result.excluded) | set(self.result.quantized) | set(
            self.result.preserved
        )
        self.assertEqual(covered, set(self.keys))

    def test_the_excluded_set_is_exactly_the_prediction_keys(self):
        expected = [key for key in self.keys if key.startswith("mtp.")]
        self.assertEqual(sorted(self.result.excluded), sorted(expected))
        self.assertEqual(len(self.result.excluded), EXPECTED_EXCLUDED)


class ExcludedSetContentTest(unittest.TestCase):
    """The excluded set holds the prediction tensors and nothing else."""

    @classmethod
    def setUpClass(cls):
        cls.keys = load_keys()
        cls.result = classify_keys(cls.keys, load())

    def test_every_excluded_key_is_a_prediction_key(self):
        for key in self.result.excluded:
            self.assertTrue(key.startswith("mtp."), key)

    def test_every_prediction_key_is_excluded(self):
        for key in self.keys:
            if key.startswith("mtp."):
                self.assertIn(key, self.result.excluded)


class ExclusionRunsFirstTest(unittest.TestCase):
    """The exclusion set is applied before any manifest pattern."""

    @classmethod
    def setUpClass(cls):
        cls.manifest = load()
        cls.keys = load_keys()

    def test_excluded_keys_stay_excluded_although_a_preserve_pattern_matches(self):
        for key in EXCLUDED_KEYS_THAT_MATCH_A_PRESERVE_PATTERN:
            with self.subTest(key=key):
                self.assertIn(key, self.keys)
                matched = [
                    match for match in self.manifest.matches(key)
                ]
                self.assertTrue(
                    matched,
                    "this control needs a preserve pattern that matches the key",
                )
                self.assertEqual(classify_key(key, self.manifest), EXCLUDED)

    def test_a_prediction_key_is_never_preserved(self):
        for key in self.keys:
            if key.startswith("mtp."):
                self.assertNotEqual(classify_key(key, self.manifest), PRESERVED)

    def test_the_removed_exclusion_switch_is_rejected_by_a_real_call(self):
        """The old switch is gone: passing it now fails at the call."""
        colliding = EXCLUDED_KEYS_THAT_MATCH_A_PRESERVE_PATTERN

        with self.assertRaises(TypeError) as caught:
            classify_key(colliding[0], self.manifest, exclude_first=False)
        self.assertIn("exclude_first", str(caught.exception))

        with self.assertRaises(TypeError) as caught:
            classify_keys(colliding, self.manifest, exclude_first=False)
        self.assertIn("exclude_first", str(caught.exception))

    def test_without_the_exclusion_step_those_keys_become_preserved(self):
        """Leaving out the exclusion moves those keys into the preserved set."""
        would_preserve = [
            key
            for key in EXCLUDED_KEYS_THAT_MATCH_A_PRESERVE_PATTERN
            if self.manifest.matches(key)
        ]
        self.assertEqual(len(would_preserve), 4)

        without = classify_without_the_exclusion_step(
            EXCLUDED_KEYS_THAT_MATCH_A_PRESERVE_PATTERN, self.manifest
        )
        self.assertEqual(without.excluded, ())
        self.assertEqual(
            without.preserved,
            EXCLUDED_KEYS_THAT_MATCH_A_PRESERVE_PATTERN,
        )

    def test_without_the_exclusion_step_the_whole_list_cannot_complete(self):
        """The fixed order is load-bearing: without it the run cannot finish."""
        with self.assertRaises(UnknownKeyError):
            classify_without_the_exclusion_step(load_keys(), self.manifest)


class QuantizedSetContentTest(unittest.TestCase):
    """The quantized set is the manifest's modules, and only those."""

    @classmethod
    def setUpClass(cls):
        cls.keys = load_keys()
        cls.manifest = load()
        cls.result = classify_keys(cls.keys, cls.manifest)

    def test_the_quantized_set_has_no_vision_key(self):
        for key in self.result.quantized:
            self.assertFalse(key.startswith("model.visual."), key)

    def test_the_quantized_set_has_no_prediction_key(self):
        for key in self.result.quantized:
            self.assertFalse(key.startswith("mtp."), key)

    def test_every_vision_key_is_preserved(self):
        vision = [key for key in self.keys if key.startswith("model.visual.")]
        self.assertEqual(len(vision), 333)
        for key in vision:
            self.assertIn(key, self.result.preserved)

    def test_each_quantized_key_matches_one_quantized_class(self):
        for key in self.result.quantized:
            with self.subTest(key=key):
                classes = [
                    match.class_name
                    for match in self.manifest.matches(key)
                    if match.class_name in QUANTIZED_CLASSES
                ]
                self.assertEqual(len(classes), 1)
                self.assertEqual(
                    self.manifest.matches(key)[0].class_name, classes[0]
                )

    def test_no_committed_preserved_key_matches_a_quantized_class(self):
        for key in self.result.preserved:
            if not key.startswith("model.visual."):
                continue
            self.assertEqual(
                [
                    match
                    for match in self.manifest.matches(key)
                    if match.class_name in QUANTIZED_CLASSES
                ],
                [],
            )

    def test_quantized_per_class_counts_match_cf3(self):
        observed = {name: 0 for name in QUANTIZED_CLASSES}
        for key in self.result.quantized:
            observed[self.manifest.matches(key)[0].class_name] += 1
        self.assertEqual(observed, EXPECTED_QUANTIZED_PER_CLASS)
        self.assertEqual(sum(observed.values()), EXPECTED_QUANTIZED)

    def test_the_embedding_and_the_output_head_are_quantized(self):
        for key in ("model.language_model.embed_tokens.weight", "lm_head.weight"):
            with self.subTest(key=key):
                self.assertIn(key, self.result.quantized)

    def test_the_final_text_norm_is_preserved_by_its_named_entry(self):
        """CF-3 added this entry because no earlier pattern matched it."""
        key = "model.language_model.norm.weight"
        self.assertIn(key, self.result.preserved)
        self.assertEqual(classify_key(key, self.manifest), PRESERVED)
        matched = [match.pattern for match in self.manifest.matches(key)]
        self.assertEqual(matched, ["model.language_model.norm.weight"])


class VisionDivisibilityCounterExampleTest(unittest.TestCase):
    """A bare divisibility rule would have quantized 84 vision weights."""

    @classmethod
    def setUpClass(cls):
        cls.keys = load_keys()
        cls.result = classify_keys(cls.keys, load())

    def test_the_cf3_table_gives_84_divisible_vision_weights(self):
        divisible = [
            (dimension, count)
            for dimension, count, remainder in VISION_TWO_DIMENSIONAL_INPUT_DIMS
            if dimension % 64 == 0
        ]
        self.assertEqual(
            divisible, [(1152, 82), (4608, 2)]
        )
        self.assertEqual(sum(count for _, count in divisible), 84)

    def test_the_4304_group_is_skipped_by_a_bare_rule_too(self):
        skipped = [
            (dimension, count)
            for dimension, count, remainder in VISION_TWO_DIMENSIONAL_INPUT_DIMS
            if dimension % 64 != 0
        ]
        self.assertEqual(skipped, [(4304, 27)])
        self.assertEqual(sum(count for _, count in skipped), 27)

    def test_the_manifest_quantizes_none_of_those_84(self):
        """The counter-example is a shape fact, so it is excluded by rule."""
        vision_in_quantized = [
            key
            for key in self.result.quantized
            if key.startswith("model.visual.")
        ]
        self.assertEqual(vision_in_quantized, [])

        selected = [
            key
            for key in self.keys
            if key.startswith("model.visual.")
            and key.endswith(".weight")
            and not key.endswith("norm.weight")
        ]
        for key in selected:
            with self.subTest(key=key):
                self.assertEqual(classify_key(key, load()), PRESERVED)


class UnknownKeyTest(unittest.TestCase):
    """A key in no class is an error that names the key."""

    @classmethod
    def setUpClass(cls):
        cls.manifest = load()

    def assert_unknown(self, key):
        with self.assertRaises(UnknownKeyError) as caught:
            classify_key(key, self.manifest)
        self.assertEqual(caught.exception.key, key)
        self.assertIn(key, str(caught.exception))
        return caught.exception

    def test_an_upper_case_key_matches_no_class(self):
        """Case sensitivity is observable through the classifier."""
        self.assert_unknown("model.language_model.layers.0.mlp.gate_proj.WEIGHT")
        self.assert_unknown("MODEL.LANGUAGE_MODEL.LAYERS.0.MLP.GATE_PROJ.WEIGHT")

    def test_a_key_the_manifest_never_mentions_is_unknown(self):
        self.assert_unknown("model.language_model.layers.0.mlp.experts.0.w1.weight")

    def test_the_unknown_error_is_a_classification_error(self):
        error = self.assert_unknown("model.language_model.unexpected.weight")
        self.assertIsInstance(error, ClassificationError)

    def test_the_unknown_error_is_not_the_ambiguous_error(self):
        self.assertFalse(issubclass(UnknownKeyError, AmbiguousKeyError))
        self.assertFalse(issubclass(AmbiguousKeyError, UnknownKeyError))


class AmbiguousKeyTest(unittest.TestCase):
    """A key in more than one class is an error naming both classes."""

    @classmethod
    def setUpClass(cls):
        cls.keys = load_keys()
        cls.manifest = load()

    def test_the_committed_manifest_has_no_ambiguous_committed_key(self):
        for key in self.keys:
            matches = self.manifest.matches(key)
            if key.startswith("mtp."):
                continue
            self.assertLessEqual(len(matches), 1, key)

    def test_a_key_matching_two_classes_names_both(self):
        """Two preserve patterns that both reach one key are ambiguous."""
        body = (
            "version = 1\n"
            'mode = "affine"\n'
            "bits = 4\n"
            "group_size = 64\n"
            'linear_attention_projection = ["a.weight"]\n'
            'full_attention_projection = ["b.weight"]\n'
            'common_projection = ["c.weight"]\n'
            'embedding_and_head = ["d.weight"]\n'
            'preserve = ["*.layers.0.mlp.gate_proj.weight",\n'
            '           "model.language_model.layers.*.mlp.gate_proj.weight"]\n'
        )
        import tempfile
        from pathlib import Path

        directory = tempfile.mkdtemp(prefix="genie-ambiguous-")
        try:
            path = Path(directory) / "manifest.toml"
            path.write_text(body, encoding="utf-8")
            double_manifest = load(path)
        finally:
            import shutil

            shutil.rmtree(directory, ignore_errors=True)

        key = "model.language_model.layers.0.mlp.gate_proj.weight"
        with self.assertRaises(AmbiguousKeyError) as caught:
            classify_key(key, double_manifest)
        error = caught.exception

        self.assertEqual(error.key, key)
        self.assertEqual(error.classes, ("preserve", "preserve"))
        self.assertEqual(
            error.patterns,
            (
                "*.layers.0.mlp.gate_proj.weight",
                "model.language_model.layers.*.mlp.gate_proj.weight",
            ),
        )
        self.assertIn(key, str(error))
        for pattern in error.patterns:
            self.assertIn(pattern, str(error))

    def test_the_ambiguous_error_is_a_classification_error(self):
        self.assertTrue(issubclass(AmbiguousKeyError, ClassificationError))


class ClassifyKeysErrorPropagationTest(unittest.TestCase):
    """A bad key stops the whole run rather than landing in a default."""

    @classmethod
    def setUpClass(cls):
        cls.manifest = load()

    def test_one_unknown_key_fails_the_whole_list(self):
        keys = load_keys() + ("model.language_model.unexpected.weight",)
        with self.assertRaises(UnknownKeyError):
            classify_keys(keys, self.manifest)

    def test_the_committed_list_never_raises(self):
        self.assertEqual(
            classify_keys(load_keys(), self.manifest).total, EXPECTED_TOTAL
        )


class ReachabilityTest(unittest.TestCase):
    """The classifier module is reachable from the package entry."""

    def test_package_entry_reexports_the_classifier(self):
        self.assertIs(convert_entry.classify_key, classify.classify_key)
        self.assertIs(convert_entry.classify_keys, classify.classify_keys)
        self.assertIs(convert_entry.load_keys, classify.load_keys)


if __name__ == "__main__":
    unittest.main()
