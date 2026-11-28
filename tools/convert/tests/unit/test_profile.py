"""CF-13: the profile matches CF-1 for the verification model.

These tests read no model directory, no source index, no converted
output and no tensor payload. The verification-model case builds its
own inputs from two recorded sources: a configuration literal written
from CF-1, and the committed key inventory `fixtures/keys-1199.json`,
which T2 read out of the source index. The schema-valid emitted index
is then built through the converter's own index writer. The reduced
case reads the committed `fixtures/profile/config-reduced.json`.

Every verification-model key traces to one of those two sources. The
text tower names are the ones CF-1 writes out layer by layer, and the
vision and prediction names come from the committed inventory, because
CF-1 records their counts and prefixes but never their individual
names. No key is written from a count here, and a test asserts the
assembled set equals the inventory as a set rather than only matching
its 1,199 length.

Both expectations are hand-written files under `fixtures/profile/`.
Neither is produced by the profile generator under test, so the
comparison is against an independent statement of the CF-1 facts.

This is a unit result. It stands in for neither a full real conversion
nor device acceptance; T16 and T19 own those claims.
"""

import json
import tempfile
import unittest
from pathlib import Path

from convert.convert.classify import (
    EXCLUDED_PREFIX,
    Classification,
    classify_keys,
    load_keys,
)
from convert.convert.index import (
    ConverterIdentity,
    EmittedTensor,
    ShardRecord,
    build_index,
)
from convert.convert.manifest import load as load_manifest
from convert.convert.profile import (
    ConfigError,
    ProfileError,
    build_profile,
    classification_from_index,
    load_config,
)
from convert.convert.reconcile import quantized_module_keys

FIXTURES = Path(__file__).resolve().parent.parent.parent / "fixtures" / "profile"
CONFIG_REDUCED = FIXTURES / "config-reduced.json"
EXPECTED_PROFILE = FIXTURES / "expected-profile.json"
EXPECTED_REDUCED_PROFILE = FIXTURES / "expected-reduced-profile.json"

# CF-1. The verification model's own numbers.
LAYER_COUNT = 64
LINEAR_LAYERS = 48
FULL_LAYERS = 16
VISION_MODULES = 333
PREDICTION_MODULES = 15
SOURCE_KEYS = 1199
# CF-1 records the per-file tensor counts, which the shard split below
# has to reproduce rather than assume.
TENSORS_IN_FIRST_SHARD = 784
TENSORS_IN_SECOND_SHARD = 400
FIRST_SOURCE = "model-00001-of-00002.safetensors"
SECOND_SOURCE = "model-00002-of-00002.safetensors"
PREDICTION_SOURCE = "mtp-bf16.safetensors"
# CF-1 records layer 58 as the split layer and names its two tensors
# that live in the second file.
SPLIT_LAYER = 58
SPLIT_LAYER_SECOND_SUFFIXES = frozenset(
    {"mlp.up_proj.weight", "post_attention_layernorm.weight"}
)

# CF-1 names the tensors each layer class carries. A linear-attention
# layer carries the four separate input projections, the output
# projection, the convolution and three one-dimensional tensors; a
# full-attention layer carries four projections and two norms. Both
# carry the three MLP projections and the two layer norms.
LINEAR_LAYER_TENSORS = (
    "linear_attn.in_proj_qkv.weight",
    "linear_attn.in_proj_z.weight",
    "linear_attn.in_proj_a.weight",
    "linear_attn.in_proj_b.weight",
    "linear_attn.out_proj.weight",
    "linear_attn.conv1d.weight",
    "linear_attn.A_log",
    "linear_attn.dt_bias",
    "linear_attn.norm.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
)
FULL_LAYER_TENSORS = (
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
)
TEXT_TOWER_PREFIX = "model.language_model.layers."
VISION_PREFIX = "model.visual."
FINAL_TEXT_NORM = "model.language_model.norm.weight"

# A stand-in byte length. CF-1 records no emitted byte total, so the
# profile carries no byte figure of its own; it carries the one the
# index reported, and these lengths only have to be self-consistent.
PLACEHOLDER_BYTES = 16


def verification_config() -> dict:
    """The verification model configuration, a literal from CF-1.

    Every number below is written from CF-1 as the spec records it.
    """
    return {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "text_config": {
            "model_type": "qwen3_5_text",
            "num_hidden_layers": LAYER_COUNT,
            "layer_types": [
                "full_attention" if index % 4 == 3 else "linear_attention"
                for index in range(LAYER_COUNT)
            ],
            "hidden_size": 5120,
            "intermediate_size": 17408,
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "vocab_size": 248320,
            "tie_word_embeddings": False,
        },
        "vision_config": {
            "model_type": "qwen3_5_vision",
            "depth": 27,
            "hidden_size": 1152,
            "intermediate_size": 4304,
            "out_hidden_size": 5120,
            "patch_size": 16,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
        },
    }


def verification_layer_keys() -> list[str]:
    """The text tower keys, from the CF-1 layer structure and counts.

    CF-1 names every tensor each layer class carries, so these names
    are the spec's own rather than generated. The test asserts that
    this set equals the text tower of the committed inventory, which
    keeps the spec text and the inventory from drifting apart.
    """
    keys = ["model.language_model.embed_tokens.weight", "lm_head.weight"]
    for index in range(LAYER_COUNT):
        suffixes = FULL_LAYER_TENSORS if index % 4 == 3 else LINEAR_LAYER_TENSORS
        for suffix in suffixes:
            keys.append(f"{TEXT_TOWER_PREFIX}{index}.{suffix}")
    keys.append(FINAL_TEXT_NORM)
    return keys


def verification_vision_keys() -> list[str]:
    """The vision modules, named by the committed key inventory.

    CF-1 records the count and the `model.visual.` prefix but not the
    individual names, so they are read from `keys-1199.json` rather
    than written out from the count. CF-1 still owns the count, which
    is asserted separately.
    """
    return sorted(key for key in load_keys() if key.startswith(VISION_PREFIX))


def verification_excluded_keys() -> list[str]:
    """The excluded prediction keys, named by the committed inventory.

    CF-1 records the count and the `mtp.` prefix but not the names, so
    they are read from the same inventory. Four of the fifteen match a
    manifest preserve pattern, and exclusion runs before any manifest
    pattern, so a key that would otherwise have joined the preserved set
    is exactly what proves it.
    """
    return sorted(key for key in load_keys() if key.startswith(EXCLUDED_PREFIX))


def verification_keys() -> list[str]:
    """Every source key of the verification model, in a stable order."""
    return sorted(
        verification_layer_keys()
        + verification_vision_keys()
        + verification_excluded_keys()
    )


def split_verification_shards() -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Split the source keys by the two source files, per CF-1.

    The first file holds the embedding, the output head and layers 0 to
    58; the second holds the rest of layer 58, layers 59 to 63, the
    final text norm and every vision module. The prediction file owns
    no output at all, because every one of its keys is excluded, so no
    excluded key is assigned to either emitted shard.
    """
    first: list[str] = []
    second: list[str] = []
    for key in verification_keys():
        if key.startswith(EXCLUDED_PREFIX):
            continue
        if key.startswith(VISION_PREFIX) or key == FINAL_TEXT_NORM:
            second.append(key)
        elif key.startswith(TEXT_TOWER_PREFIX):
            rest = key[len(TEXT_TOWER_PREFIX) :]
            index = int(rest.split(".", 1)[0])
            suffix = rest.split(".", 1)[1]
            if index > SPLIT_LAYER or (
                index == SPLIT_LAYER and suffix in SPLIT_LAYER_SECOND_SUFFIXES
            ):
                second.append(key)
            else:
                first.append(key)
        else:
            first.append(key)
    return tuple(first), tuple(second)


def reduced_keys() -> tuple[str, ...]:
    """A key set whose transform counts match the reduced fixture.

    Two layers give four layer norms; the one full-attention layer adds
    a q and a k norm; the final norm closes the set at seven. The one
    linear-attention layer carries the one conv1d. The excluded tower
    contributes one norm-pattern key of its own, and because its tensors
    are never loaded it must not enter the transform count.
    """
    keys = [
        "model.language_model.layers.0.input_layernorm.weight",
        "model.language_model.layers.1.input_layernorm.weight",
        "model.language_model.layers.0.post_attention_layernorm.weight",
        "model.language_model.layers.1.post_attention_layernorm.weight",
        "model.language_model.layers.1.self_attn.q_norm.weight",
        "model.language_model.layers.1.self_attn.k_norm.weight",
        FINAL_TEXT_NORM,
        "model.language_model.layers.0.linear_attn.conv1d.weight",
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
        "model.language_model.layers.1.self_attn.q_proj.weight",
        "model.language_model.layers.0.mlp.gate_proj.weight",
        "model.language_model.embed_tokens.weight",
        "lm_head.weight",
        "model.visual.patch_embed.weight",
        "mtp.layers.0.fc.weight",
        "mtp.layers.0.input_layernorm.weight",
    ]
    return tuple(sorted(keys))


def classify(keys: tuple[str, ...]) -> Classification:
    return classify_keys(keys, load_manifest())


def build_emitted_index(
    shards: tuple[tuple[str, tuple[str, ...]], ...],
    classification: Classification,
    *,
    pad_keys: tuple[str, ...] = (),
    pad_bytes: int = 0,
) -> dict:
    """Build a schema-valid emitted index through the converter's writer.

    The index is produced by `build_index`, the same function the drive
    uses, so the document under test satisfies the CF-4 and CF-6 schema
    rather than a hand-rolled approximation of it.
    """
    quantized = set(classification.quantized)
    records = []
    for source, source_keys in shards:
        emitted = []
        for key in source_keys:
            if key in quantized:
                emitted.extend(
                    EmittedTensor(name=name, nbytes=PLACEHOLDER_BYTES, source_key=key)
                    for name in quantized_module_keys(key)
                )
            else:
                emitted.append(
                    EmittedTensor(
                        name=key, nbytes=PLACEHOLDER_BYTES, source_key=key
                    )
                )
        records.append(
            ShardRecord(
                source=source,
                source_sha256="0" * 64,
                source_keys=source_keys,
                emitted=tuple(emitted),
                pad_keys=pad_keys,
                pad_bytes=pad_bytes,
            )
        )
    return build_index(
        tuple(records),
        classification=classification,
        manifest=load_manifest(),
        converter=ConverterIdentity(name="test", version="0"),
    )


def verification_index() -> tuple[dict, Classification]:
    first, second = split_verification_shards()
    classification = classify(tuple(verification_keys()))
    index = build_emitted_index(
        ((FIRST_SOURCE, first), (SECOND_SOURCE, second)),
        classification,
        # One real padding entry, so a count that let padding through
        # would be visibly wrong.
        pad_keys=("__genie_align_0",),
        pad_bytes=8,
    )
    return index, classification


def reduced_index() -> tuple[dict, Classification]:
    classification = classify(reduced_keys())
    # The excluded keys belong to a source file that owns no output, so
    # they are not among the emitted shard's source keys.
    emitted_keys = tuple(key for key in reduced_keys() if not key.startswith("mtp."))
    index = build_emitted_index((("mini.safetensors", emitted_keys),), classification)
    return index, classification


def comparable(profile: dict) -> dict:
    """The profile reshaped into the form the expectations are written in.

    The transforms and the shard mapping become lookups, because those
    are facts the expectations state by name rather than by position.
    """
    shaped = dict(profile)
    shaped["one_time_transforms"] = {
        item["name"]: item["target_count"] for item in profile["one_time_transforms"]
    }
    shaped["shard_sources"] = {
        output: record["source"]
        for output, record in profile["shard_mapping"].items()
    }
    return shaped


def load_expectation(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def assert_leaves(
    case, expected: dict, actual: dict, path: str = "profile"
) -> None:
    """Assert every recorded leaf of `expected` against `actual`."""
    for key, value in expected.items():
        if key.startswith("_"):
            continue
        case.assertIn(key, actual, f"{path} records no '{key}'")
        if isinstance(value, dict):
            assert_leaves(case, value, actual[key], f"{path}.{key}")
        else:
            case.assertEqual(value, actual[key], path)


class VerificationProfileTest(unittest.TestCase):
    """CF-13: the verification model's profile matches the CF-1 facts."""

    def test_every_source_key_traces_to_a_recorded_source(self):
        """T9 requires that no key and no shape is invented.

        The assembled set is compared to the committed inventory as a
        set, not to its 1,199 length, so a swapped or invented name
        fails even when the count still holds.
        """
        self.assertEqual(set(verification_keys()), set(load_keys()))

    def test_the_CF_1_tensor_classes_still_hold_over_real_names(self):
        """The counts stay CF-1's; the names come from the inventory."""
        keys = verification_keys()
        self.assertEqual(len(keys), SOURCE_KEYS)
        self.assertEqual(len(verification_vision_keys()), VISION_MODULES)
        self.assertEqual(len(verification_excluded_keys()), PREDICTION_MODULES)
        self.assertEqual(
            len([key for key in keys if not key.startswith(EXCLUDED_PREFIX)]),
            SOURCE_KEYS - PREDICTION_MODULES,
        )

    def test_exclusion_runs_before_any_manifest_pattern(self):
        """A real excluded key also matches a manifest preserve pattern.

        The committed prediction names carry norm-pattern suffixes of
        their own, so the ordering is proved on real keys.
        """
        manifest = load_manifest()
        overlapping = [
            key for key in verification_excluded_keys() if manifest.matches(key)
        ]
        self.assertTrue(overlapping, "no excluded key matches a preserve pattern")
        classification = classify(tuple(verification_keys()))
        for key in overlapping:
            self.assertIn(key, classification.excluded)
            self.assertNotIn(key, classification.preserved)

    def test_the_generated_profile_matches_the_hand_written_expectation(self):
        index, classification = verification_index()
        profile = build_profile(verification_config(), index, runtime_files=())
        assert_leaves(
            self, load_expectation(EXPECTED_PROFILE), comparable(profile)
        )
        # The classification is recovered from the index, not passed in.
        self.assertEqual(len(classification.quantized), 498)

    def test_the_shard_split_reproduces_the_CF_1_file_tensor_counts(self):
        """The two source files hold 784 and 400 tensors, per CF-1.

        These counts are a fact about the source shards rather than a
        field the profile records, so they are asserted here: a shard
        split that drifted would change them even though the profile
        document stayed identical.
        """
        first, second = split_verification_shards()
        self.assertEqual(len(first), TENSORS_IN_FIRST_SHARD)
        self.assertEqual(len(second), TENSORS_IN_SECOND_SHARD)

    def test_the_excluded_tower_owns_no_output_file(self):
        """CF-2: the prediction file is neither renamed nor emitted."""
        index, _ = verification_index()
        self.assertNotIn(
            PREDICTION_SOURCE, json.dumps(index["metadata"]["source_shards"])
        )
        self.assertNotIn(
            PREDICTION_SOURCE.replace(".safetensors", "-q4g64.safetensors"),
            index["weight_map"].values(),
        )

    def test_no_inventory_count_includes_padding(self):
        """Padding is recorded apart and reaches no count."""
        index, _ = verification_index()
        profile = build_profile(verification_config(), index, runtime_files=())
        inventory = profile["tensor_inventory"]
        emitted = len(index["weight_map"])
        self.assertEqual(inventory["emitted_tensors"], emitted)
        self.assertNotIn(
            inventory["emitted_tensors"], {len(index["padding_map"])}
        )
        # total_size counts real bytes only, so the padding figure is
        # reported beside it and never inside it.
        self.assertEqual(
            inventory["emitted_total_size"], emitted * PLACEHOLDER_BYTES
        )
        self.assertGreater(index["metadata"]["alignment_pad_bytes_total"], 0)
        self.assertEqual(inventory["emitted_total_size"], emitted * PLACEHOLDER_BYTES)

    def test_the_classes_come_from_the_index_and_agree_with_the_manifest(self):
        """The index is the source, and it reproduces the CF-3 split."""
        index, classification = verification_index()
        recovered = classification_from_index(index)
        self.assertEqual(recovered, classification)
        self.assertEqual(len(recovered.quantized), 498)
        self.assertEqual(len(recovered.preserved), 686)
        self.assertEqual(len(recovered.excluded), 15)
        self.assertEqual(recovered.total, 1199)

    def test_every_excluded_key_is_a_prediction_key(self):
        index, _ = verification_index()
        profile = build_profile(verification_config(), index, runtime_files=())
        for key in profile["excluded_keys"]:
            self.assertTrue(key.startswith("mtp."), key)

    def test_the_shard_mapping_names_both_output_files(self):
        index, _ = verification_index()
        profile = build_profile(verification_config(), index, runtime_files=())
        self.assertEqual(
            sorted(profile["shard_mapping"]),
            [
                "model-00001-of-00002-q4g64.safetensors",
                "model-00002-of-00002-q4g64.safetensors",
            ],
        )


class ReducedProfileTest(unittest.TestCase):
    """CF-13: the reduced fixture profile matches its own expectation."""

    def test_the_reduced_fixture_passes_the_configuration_gate(self):
        config = load_config(CONFIG_REDUCED)
        self.assertEqual(config["text_config"]["num_hidden_layers"], 2)

    def test_the_generated_profile_matches_the_hand_written_expectation(self):
        index, _ = reduced_index()
        profile = build_profile(load_config(CONFIG_REDUCED), index, runtime_files=())
        assert_leaves(
            self,
            load_expectation(EXPECTED_REDUCED_PROFILE),
            comparable(profile),
        )

    def test_the_reduced_transform_counts_derive_from_its_own_layers(self):
        index, _ = reduced_index()
        profile = build_profile(load_config(CONFIG_REDUCED), index, runtime_files=())
        transforms = {item["name"]: item for item in profile["one_time_transforms"]}
        self.assertEqual(transforms["norm_offset"]["target_count"], 7)
        self.assertEqual(transforms["conv1d_axes"]["target_count"], 1)
        # The excluded tower's norm-pattern key is never loaded.
        self.assertEqual(profile["excluded_count"], 2)

    def test_the_profile_keeps_the_declared_vision_model_type(self):
        """An accepted spelling is recorded as the configuration wrote it."""
        index, _ = reduced_index()
        document = load_config(CONFIG_REDUCED)
        document["vision_config"]["model_type"] = "qwen3_5"
        profile = build_profile(document, index, runtime_files=())
        self.assertEqual(profile["vision_config"]["model_type"], "qwen3_5")


class RefusalTest(unittest.TestCase):
    """A refusal names what it found and never writes a profile."""

    def test_refuses_an_unknown_architecture(self):
        with self.assertRaises(ConfigError) as caught:
            load_config(self._config_with({"architectures": ["OtherForCausalLM"]}))
        self.assertIn("OtherForCausalLM", str(caught.exception))

    def test_refuses_an_unknown_vision_model_type(self):
        document = load_config(CONFIG_REDUCED)
        document["vision_config"]["model_type"] = "qwen3_vl"
        path = self._write_config(document)
        self.addCleanup(path.unlink)
        with self.assertRaises(ConfigError) as caught:
            load_config(path)
        self.assertIn("qwen3_vl", str(caught.exception))

    def test_refuses_an_index_whose_padding_leaks_into_the_weight_map(self):
        index, _ = reduced_index()
        pad_key = next(iter(index["padding_map"])) if index["padding_map"] else None
        if pad_key is None:
            pad_key = "__genie_align_0"
            index["padding_map"] = {"mini-q4g64.safetensors": [pad_key]}
        index["weight_map"][pad_key] = "mini-q4g64.safetensors"
        with self.assertRaises(ProfileError) as caught:
            build_profile(load_config(CONFIG_REDUCED), index, runtime_files=())
        self.assertIn(pad_key, str(caught.exception))

    def test_refuses_a_module_whose_companions_are_incomplete(self):
        index, classification = reduced_index()
        module = classification.quantized[0]
        dropped = quantized_module_keys(module)[2]
        del index["weight_map"][dropped]
        with self.assertRaises(ProfileError) as caught:
            build_profile(load_config(CONFIG_REDUCED), index, runtime_files=())
        self.assertIn(dropped, str(caught.exception))

    def test_refuses_a_key_set_that_disagrees_with_the_configuration(self):
        """The transform counts are checked, not merely recorded."""
        index, classification = reduced_index()
        broken = Classification(
            excluded=classification.excluded,
            quantized=classification.quantized,
            preserved=tuple(
                key for key in classification.preserved if key != FINAL_TEXT_NORM
            ),
        )
        with self.assertRaises(ProfileError) as caught:
            build_profile(
                load_config(CONFIG_REDUCED), index, classification=broken,
                runtime_files=(),
            )
        self.assertIn("norm-offset", str(caught.exception))

    def test_refuses_an_index_without_metadata(self):
        with self.assertRaises(ProfileError):
            build_profile(
                load_config(CONFIG_REDUCED), {}, runtime_files=()
            )

    def test_refuses_an_index_without_a_usable_alignment(self):
        index, _ = reduced_index()
        del index["metadata"]["alignment"]
        with self.assertRaises(ProfileError) as caught:
            build_profile(load_config(CONFIG_REDUCED), index, runtime_files=())
        self.assertIn("alignment", str(caught.exception))

    def _config_with(self, overrides: dict) -> Path:
        document = load_config(CONFIG_REDUCED)
        document.update(overrides)
        path = self._write_config(document)
        self.addCleanup(path.unlink)
        return path

    def _write_config(self, document: dict) -> Path:
        return write_json(document)


class ProfileCommandTest(unittest.TestCase):
    """The command entry really builds the profile from its two inputs."""

    def setUp(self):
        self.workspace = tempfile.TemporaryDirectory()
        self.addCleanup(self.workspace.cleanup)
        self.root = Path(self.workspace.name)

    def _run(self, config: Path, index: dict) -> tuple[int, Path]:
        index_path = write_json(index, self.root / "index.json")
        out = self.root / "profile.json"
        from convert.cli import main

        code = main(
            [
                "profile",
                "--config",
                str(config),
                "--index",
                str(index_path),
                "--out",
                str(out),
            ]
        )
        return code, out

    def test_the_command_writes_the_reduced_profile(self):
        index, _ = reduced_index()
        code, out = self._run(CONFIG_REDUCED, index)
        self.assertEqual(code, 0)
        self.assertTrue(out.exists())
        profile = json.loads(out.read_text(encoding="utf-8"))
        assert_leaves(
            self, load_expectation(EXPECTED_REDUCED_PROFILE), comparable(profile)
        )

    def test_the_command_refuses_an_unknown_architecture_and_writes_nothing(self):
        document = load_config(CONFIG_REDUCED)
        document["architectures"] = ["OtherForCausalLM"]
        config_path = write_json(document, self.root / "config.json")
        index, _ = reduced_index()
        code, out = self._run(config_path, index)
        self.assertEqual(code, 1)
        self.assertFalse(out.exists())


def write_json(document: dict, target: Path | None = None) -> Path:
    if target is None:
        handle = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        path = Path(handle.name)
        handle.close()
    else:
        path = target
    path.write_text(json.dumps(document, indent=2, sort_keys=True), encoding="utf-8")
    return path


if __name__ == "__main__":
    unittest.main()
