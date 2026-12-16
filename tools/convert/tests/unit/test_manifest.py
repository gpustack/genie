"""Manifest parsing, content digest and pattern semantics.

These tests read the committed manifest and the committed key list. They
open no model directory, read no tensor payload and read no tensor
header.
"""

import contextlib
import hashlib
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

# The light gate runs with `tools` on the path, so `convert` is the
# tool directory and the implementation package is `convert.convert`.
import convert.convert as convert_entry
from convert.convert import classify, manifest
from convert.convert.manifest import (
    MANIFEST_PATH,
    ManifestError,
    load,
    validate_against_keys,
)

COMMITTED_BODY = MANIFEST_PATH.read_text(encoding="utf-8")

# The CF-3 default manifest body, kept here as the reference the
# committed file is compared against.
CF3_QUANTIZED = {
    "linear_attention_projection": (
        "model.language_model.layers.*.linear_attn.in_proj_qkv.weight",
        "model.language_model.layers.*.linear_attn.in_proj_z.weight",
        "model.language_model.layers.*.linear_attn.in_proj_a.weight",
        "model.language_model.layers.*.linear_attn.in_proj_b.weight",
        "model.language_model.layers.*.linear_attn.out_proj.weight",
    ),
    "full_attention_projection": (
        "model.language_model.layers.*.self_attn.q_proj.weight",
        "model.language_model.layers.*.self_attn.k_proj.weight",
        "model.language_model.layers.*.self_attn.v_proj.weight",
        "model.language_model.layers.*.self_attn.o_proj.weight",
    ),
    "common_projection": (
        "model.language_model.layers.*.mlp.gate_proj.weight",
        "model.language_model.layers.*.mlp.up_proj.weight",
        "model.language_model.layers.*.mlp.down_proj.weight",
    ),
    "embedding_and_head": (
        "model.language_model.embed_tokens.weight",
        "lm_head.weight",
    ),
}

CF3_PRESERVE = (
    "model.visual.*",
    "model.language_model.norm.weight",
    "*.input_layernorm.weight",
    "*.post_attention_layernorm.weight",
    "*.self_attn.q_norm.weight",
    "*.self_attn.k_norm.weight",
    "*.linear_attn.norm.weight",
    "*.linear_attn.A_log",
    "*.linear_attn.dt_bias",
    "*.linear_attn.conv1d.weight",
)

# A negative control injects one vision module into a quantized class.
# The pattern matches real keys of the committed list, so the rejection
# is exercised against real modules and not against a made-up string.
INJECTED_VISION_PATTERN = "model.visual.blocks.*.mlp.linear_fc1.weight"

# A second negative control injects a pattern that a quantized class
# already carries, so two quantized patterns match the same key.
INJECTED_OVERLAP_PATTERN = "model.language_model.layers.*.self_attn.q_proj.weight"

ANCHOR_LINE = '    "model.language_model.layers.*.mlp.down_proj.weight",\n'

# A minimal valid body. The malformed cases below mutate it, so a
# rejection can only come from the mutation and not from a body that was
# already invalid.
MINIMAL_BODY = """version = 1
mode = "affine"
bits = 4
group_size = 64
linear_attention_projection = ["a.weight"]
full_attention_projection = ["b.weight"]
common_projection = ["c.weight"]
embedding_and_head = ["d.weight"]
preserve = ["e.weight"]
"""


@contextlib.contextmanager
def inline_manifest(body):
    """Write `body` to a temporary manifest file and yield its path.

    The negative controls live in this file rather than in a new
    committed fixture path.
    """
    directory = tempfile.mkdtemp(prefix="genie-manifest-")
    path = Path(directory) / "manifest.toml"
    path.write_text(body, encoding="utf-8")
    try:
        yield path
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def with_injected_pattern(pattern):
    """Return the committed body with `pattern` added to a quantized class."""
    body = COMMITTED_BODY.replace(
        ANCHOR_LINE, ANCHOR_LINE + f'    "{pattern}",\n'
    )
    if body == COMMITTED_BODY:
        raise AssertionError("the anchor line is absent from the committed body")
    return body


def mutate(body, original, replacement):
    """Return `body` with one literal edit applied, and fail if it missed."""
    edited = body.replace(original, replacement, 1)
    if edited == body:
        raise AssertionError(f"the literal {original!r} is absent from the test body")
    return edited


class CommittedManifestTest(unittest.TestCase):
    """The committed manifest carries the CF-3 body unchanged."""

    def test_loads_the_cf3_scalar_fields(self):
        loaded = load()
        self.assertEqual(loaded.version, 1)
        self.assertEqual(loaded.mode, "affine")
        self.assertEqual(loaded.bits, 4)
        self.assertEqual(loaded.group_size, 64)

    def test_quantized_classes_are_the_cf3_patterns_in_order(self):
        loaded = load()
        for name, expected in CF3_QUANTIZED.items():
            with self.subTest(class_name=name):
                self.assertIn(name, dict(loaded.quantized))
                self.assertEqual(dict(loaded.quantized)[name], expected)

    def test_preserve_is_the_cf3_patterns_in_order(self):
        loaded = load()
        self.assertEqual(loaded.preserve, CF3_PRESERVE)

    def test_reports_only_the_cf3_quantized_classes(self):
        loaded = load()
        self.assertEqual(
            tuple(name for name, _ in loaded.quantized),
            manifest.QUANTIZED_CLASSES,
        )

    def test_is_reachable_from_the_package_entry(self):
        self.assertIs(convert_entry.load_manifest, manifest.load)


class ContentDigestTest(unittest.TestCase):
    """The digest identifies the manifest's exact bytes."""

    def test_digest_is_the_sha256_of_the_file_bytes(self):
        loaded = load()
        expected = hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest()
        self.assertEqual(loaded.digest, expected)

    def test_digest_is_stable_across_loads(self):
        self.assertEqual(load().digest, load().digest)

    def test_digest_is_not_taken_over_a_normalized_object(self):
        """Two bodies that parse to the same manifest digest differently.

        The two bodies differ only in layout, so a digest taken over the
        parsed object would collapse them into one value. A digest over
        the exact bytes keeps them apart, which is the identity the
        output index records.
        """
        reordered = mutate(MINIMAL_BODY, 'version = 1\n', "")
        reordered = reordered + "\nversion = 1\n"
        indented = MINIMAL_BODY.replace("\n", "\n\n")

        with inline_manifest(MINIMAL_BODY) as plain_path:
            plain = load(plain_path)
        with inline_manifest(reordered) as reordered_path:
            moved = load(reordered_path)
        with inline_manifest(indented) as indented_path:
            spaced = load(indented_path)

        self.assertEqual(plain.quantized, moved.quantized)
        self.assertEqual(plain.quantized, spaced.quantized)
        self.assertEqual(plain.preserve, moved.preserve)
        self.assertEqual(plain.preserve, spaced.preserve)
        self.assertEqual(plain.version, moved.version)
        self.assertEqual(plain.version, spaced.version)

        self.assertNotEqual(plain.digest, moved.digest)
        self.assertNotEqual(plain.digest, spaced.digest)

    def test_digest_matches_the_bytes_on_disk_not_a_reparse(self):
        """Editing one byte of an unrelated part moves the digest."""
        edited_body = mutate(MINIMAL_BODY, 'mode = "affine"', 'mode = "affine" ')
        with inline_manifest(MINIMAL_BODY) as plain_path:
            plain = load(plain_path)
        with inline_manifest(edited_body) as edited_path:
            edited = load(edited_path)
        self.assertEqual(plain.mode, edited.mode)
        self.assertNotEqual(plain.digest, edited.digest)


class PatternSemanticsTest(unittest.TestCase):
    """Matching is `fnmatch.fnmatchcase` and nothing else."""

    def test_matching_is_case_sensitive(self):
        loaded = load()
        key = "model.language_model.layers.0.mlp.gate_proj.weight"
        self.assertEqual(loaded.matches(key)[0].pattern, CF3_QUANTIZED["common_projection"][0])
        for variant in (
            key.upper(),
            "model.language_model.Layers.0.mlp.gate_proj.weight",
            "model.language_model.layers.0.mlp.GATE_PROJ.weight",
        ):
            with self.subTest(key=variant):
                self.assertEqual(loaded.matches(variant), ())

    def test_one_star_crosses_dots(self):
        loaded = load()
        key = "model.language_model.layers.0.input_layernorm.weight"
        matched = loaded.matches(key)
        self.assertEqual(matched[0].pattern, "*.input_layernorm.weight")

        # The span the leading star covers contains dots, so the star
        # matched across segment boundaries rather than inside one name.
        span = key[: -len(".input_layernorm.weight")]
        self.assertEqual(key, span + ".input_layernorm.weight")
        self.assertIn(".", span)
        self.assertGreater(span.count("."), 1)

    def test_one_star_reaches_a_deeper_match_than_a_single_segment(self):
        loaded = load()
        pattern = "model.language_model.layers.*.mlp.gate_proj.weight"
        shallow = "model.language_model.layers.0.mlp.gate_proj.weight"
        deep = "model.language_model.layers.0.extra.mlp.gate_proj.weight"
        self.assertTrue(loaded.matches(shallow))
        self.assertTrue(loaded.matches(deep))
        self.assertEqual(
            [m.pattern for m in loaded.matches(deep) if m.pattern == pattern],
            [pattern],
        )


class MalformedManifestTest(unittest.TestCase):
    """A malformed manifest returns a `ManifestError` and nothing else."""

    def test_minimal_valid_body_loads(self):
        with inline_manifest(MINIMAL_BODY) as path:
            loaded = load(path)
        self.assertEqual(loaded.version, 1)
        self.assertEqual(loaded.preserve, ("e.weight",))

    def assert_rejected(self, body, needle):
        with inline_manifest(body) as path:
            with self.assertRaises(ManifestError) as caught:
                load(path)
        self.assertIn(needle, str(caught.exception))

    def test_rejects_text_that_is_not_toml(self):
        self.assert_rejected("this is = = not toml\n", "TOML")

    def test_rejects_an_empty_body(self):
        self.assert_rejected("", "empty")

    def test_rejects_a_missing_version(self):
        body = mutate(MINIMAL_BODY, "version = 1\n", "")
        self.assert_rejected(body, "version")

    def test_rejects_a_non_integer_version(self):
        body = mutate(MINIMAL_BODY, "version = 1", 'version = "1"')
        self.assert_rejected(body, "version")

    def test_rejects_a_non_integer_bits(self):
        body = mutate(MINIMAL_BODY, "bits = 4", 'bits = "4"')
        self.assert_rejected(body, "bits")

    def test_rejects_a_non_integer_group_size(self):
        body = mutate(MINIMAL_BODY, "group_size = 64", 'group_size = "64"')
        self.assert_rejected(body, "group_size")

    def test_rejects_a_missing_quantized_class(self):
        body = mutate(
            MINIMAL_BODY, 'full_attention_projection = ["b.weight"]\n', ""
        )
        self.assert_rejected(body, "full_attention_projection")

    def test_rejects_a_missing_preserve_class(self):
        body = mutate(MINIMAL_BODY, 'preserve = ["e.weight"]\n', "")
        self.assert_rejected(body, "preserve")

    def test_rejects_an_empty_class(self):
        body = mutate(MINIMAL_BODY, 'common_projection = ["c.weight"]', "common_projection = []")
        self.assert_rejected(body, "common_projection")

    def test_rejects_a_non_string_pattern(self):
        body = mutate(MINIMAL_BODY, '["c.weight"]', "[7]")
        self.assert_rejected(body, "common_projection")

    def test_rejects_an_empty_pattern(self):
        body = mutate(MINIMAL_BODY, '["c.weight"]', '[""]')
        self.assert_rejected(body, "common_projection")

    def test_rejects_an_unknown_top_level_key(self):
        """A misspelled class name would silently drop its patterns."""
        body = MINIMAL_BODY + '\npreserved = ["f.weight"]\n'
        self.assert_rejected(body, "preserved")

    def test_rejects_a_missing_file(self):
        missing = Path(tempfile.gettempdir()) / "genie-no-such-manifest.toml"
        with self.assertRaises(ManifestError) as caught:
            load(missing)
        self.assertIn("cannot read manifest", str(caught.exception))


class NegativeControlVisionModuleTest(unittest.TestCase):
    """A manifest that quantizes one vision module is rejected."""

    def setUp(self):
        self.keys = classify.load_keys()
        self.body = with_injected_pattern(INJECTED_VISION_PATTERN)

    def test_committed_manifest_is_accepted_against_the_real_keys(self):
        validate_against_keys(load(), self.keys)

    def test_rejects_a_manifest_adding_one_vision_module(self):
        with inline_manifest(self.body) as path:
            loaded = load(path)
        with self.assertRaises(ManifestError) as caught:
            validate_against_keys(loaded, self.keys)
        message = str(caught.exception)

        self.assertIn(INJECTED_VISION_PATTERN, message)
        self.assertIn("model.visual.", message)

        # The rejection must name a real module of the committed key
        # list, not a string the test made up.
        named = [key for key in self.keys if key in message]
        self.assertTrue(named, "the error names no committed vision key")
        for key in named:
            self.assertIn(key, self.keys)
            self.assertTrue(key.startswith("model.visual."))
            self.assertTrue(
                loaded.matches(key),
                "the named key matches no injected pattern",
            )

    def test_the_injected_pattern_matches_real_vision_keys(self):
        """The control is only meaningful if it really selects modules."""
        with inline_manifest(self.body) as path:
            loaded = load(path)
        selected = [
            key
            for key in self.keys
            if any(
                match.pattern == INJECTED_VISION_PATTERN
                for match in loaded.matches(key)
            )
        ]
        self.assertEqual(selected, sorted(selected, key=self.keys.index))
        self.assertTrue(selected)
        for key in selected:
            self.assertTrue(key.startswith("model.visual."))


class NegativeControlOverlappingPatternsTest(unittest.TestCase):
    """Two quantized patterns that match one key are rejected."""

    def setUp(self):
        self.keys = classify.load_keys()
        self.body = with_injected_pattern(INJECTED_OVERLAP_PATTERN)

    def test_rejects_two_overlapping_quantized_patterns(self):
        with inline_manifest(self.body) as path:
            loaded = load(path)
        with self.assertRaises(ManifestError) as caught:
            validate_against_keys(loaded, self.keys)
        message = str(caught.exception)

        # Both offending patterns are named, and one of them is the
        # pattern the class already carried.
        self.assertIn(INJECTED_OVERLAP_PATTERN, message)
        self.assertIn(CF3_QUANTIZED["full_attention_projection"][0], message)
        self.assertIn("common_projection", message)
        self.assertIn("full_attention_projection", message)

    def test_the_overlap_is_real_on_the_committed_keys(self):
        with inline_manifest(self.body) as path:
            loaded = load(path)
        both = [
            key
            for key in self.keys
            if len(
                [
                    match
                    for match in loaded.matches(key)
                    if match.pattern
                    in (INJECTED_OVERLAP_PATTERN, CF3_QUANTIZED["full_attention_projection"][0])
                ]
            )
            == 2
        ]
        self.assertTrue(both)
        for key in both:
            self.assertTrue(key.endswith("self_attn.q_proj.weight"))


class LightLaneIsolationTest(unittest.TestCase):
    """The package reaches no model directory and no native runtime."""

    PACKAGE_DIR = Path(convert_entry.__file__).resolve().parent

    def test_package_holds_no_absolute_path(self):
        """No absolute literal, so the package cannot open a model file."""
        import ast

        for module in sorted(self.PACKAGE_DIR.glob("*.py")):
            with self.subTest(module=module.name):
                tree = ast.parse(module.read_text(encoding="utf-8"))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Constant) and isinstance(node.value, str):
                        self.assertFalse(
                            node.value.startswith("/"),
                            f"{module.name} holds the absolute path {node.value!r}",
                        )

    def test_package_imports_only_the_standard_library(self):
        import ast

        # Every statically named import in the package is standard
        # library. The native runtime is not on this list anywhere:
        # numpy and MLX load only at call time, through importlib, and
        # the sys.modules guard below asserts importing the package
        # loads none of them.
        allowed = {
            "fnmatch",
            "hashlib",
            "json",
            "tomllib",
            "dataclasses",
            "pathlib",
            "__future__",
            "struct",
            "shutil",
            "argparse",
            "sys",
            "importlib",
            "collections",
            "math",
            "os",
            "re",
            "urllib",
        }
        for module in sorted(self.PACKAGE_DIR.glob("*.py")):
            with self.subTest(module=module.name):
                tree = ast.parse(module.read_text(encoding="utf-8"))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            self.assertIn(alias.name.split(".")[0], allowed)
                    if isinstance(node, ast.ImportFrom) and node.level == 0:
                        self.assertIn(node.module.split(".")[0], allowed)

    def test_no_native_runtime_is_loaded_by_importing_the_package(self):
        self.assertNotIn("mlx", sys.modules)
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("safetensors", sys.modules)


if __name__ == "__main__":
    unittest.main()
