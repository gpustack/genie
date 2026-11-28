"""CF-4 shard mapping and the CF-4/CF-6 output index metadata.

Every fixture here is generated in a temporary directory from the
committed key list. No model directory, no real source index and no real
shard is opened, and no tensor payload of model scale is built: every
payload is a few hundred bytes of real little-endian bytes whose length
comes from its dtype and shape.

The shard ownership is the point of the fixture. Layer 58 is the split
layer in CF-2, with 12 of its tensors in the first source file and 2 in
the second, so the fixture reproduces that ownership and the test asserts
the emitted set is split the same way. Ownership follows the source file
that held the tensor, never the layer, so no test in this file may group
by layer.

Expected failures are `IndexBuildError`. Nothing here writes outside its
own temporary directory.
"""

import json
import shutil
import struct
import tempfile
import unittest
from pathlib import Path

from convert.convert import layout
from convert.convert.classify import KEYS_FIXTURE_PATH, classify_keys
from convert.convert.index import (
    ConverterIdentity,
    EmittedTensor,
    IndexBuildError,
    ShardRecord,
    build_index,
    output_name,
)
from convert.convert.layout import ALIGNMENT, PAD_PREFIX
from convert.convert.manifest import load as load_manifest

SOURCE_ONE = "model-00001-of-00002.safetensors"
SOURCE_TWO = "model-00002-of-00002.safetensors"
SOURCE_EXCLUDED = "mtp-bf16.safetensors"

# CF-2: layer 58 is the split layer. Twelve of its tensors sit in the
# first source file, ending at `mlp.gate_proj.weight`, and two sit in the
# second. Every name below is read from the committed key list, and the
# test asserts that rather than trusting this tuple.
LAYER_58_PREFIX = "model.language_model.layers.58."
LAYER_58_SPLIT_LAST_IN_FIRST = f"{LAYER_58_PREFIX}mlp.gate_proj.weight"
LAYER_58_IN_SECOND = (
    f"{LAYER_58_PREFIX}mlp.up_proj.weight",
    f"{LAYER_58_PREFIX}post_attention_layernorm.weight",
)

SOURCE_ONE_EXTRA = (LAYER_58_SPLIT_LAST_IN_FIRST,)
SOURCE_TWO_EXTRA = (
    "model.language_model.norm.weight",
    "model.language_model.layers.59.mlp.gate_proj.weight",
)

# Preserved tensors keep their source dtype and shape byte for byte, so
# the fixture shape is the emitted shape. Three of the sizes leave the
# next 64-byte boundary short, so the shards carry real padding without
# any padding figure being written down here.
PRESERVED_SHAPES = {
    f"{LAYER_58_PREFIX}input_layernorm.weight": ("BF16", (24,)),
    f"{LAYER_58_PREFIX}linear_attn.A_log": ("BF16", (48,)),
    f"{LAYER_58_PREFIX}linear_attn.conv1d.weight": ("BF16", (8, 2, 2)),
    f"{LAYER_58_PREFIX}linear_attn.dt_bias": ("BF16", (48,)),
    f"{LAYER_58_PREFIX}linear_attn.norm.weight": ("BF16", (24,)),
    f"{LAYER_58_PREFIX}post_attention_layernorm.weight": ("BF16", (48,)),
    "model.language_model.norm.weight": ("BF16", (64,)),
    "model.language_model.layers.59.input_layernorm.weight": ("BF16", (24,)),
}

# CF-3: a quantized module of output width `out` and input width `in`
# emits a packed `.weight` of 32-bit container type shaped `[out, in/8]`
# plus `.scales` and `.biases` of bfloat16 shaped `[out, in/64]`. The
# fixture uses a tiny module so the payload stays small; the shapes are
# derived from these two widths and never written as byte counts.
MODULE_WIDTHS = (4, 64)

ITEM_BYTES = {
    "U8": 1,
    "I8": 1,
    "F16": 2,
    "BF16": 2,
    "I16": 2,
    "U16": 2,
    "F32": 4,
    "I32": 4,
    "U32": 4,
    "I64": 8,
    "F64": 8,
}

CONVERTER = ConverterIdentity(name="genie-convert", version="0.0.0-fixture")

# A digest stands in for a real content hash. The index records what the
# caller measured; this suite never reads a model file to measure one.
SOURCE_ONE_SHA = "1" * 64
SOURCE_TWO_SHA = "2" * 64


def nbytes_of(dtype, shape):
    """Stored byte count implied by a dtype and a shape."""
    size = ITEM_BYTES[dtype]
    count = 1
    for dimension in shape:
        count *= dimension
    return count * size


def packed_shape(widths):
    out, width = widths
    return (out, width // 8)


def scales_shape(widths):
    out, width = widths
    return (out, width // 64)


def module_keys(weight_key):
    """The three emitted keys of one quantized module, in write order."""
    base = weight_key[: -len(".weight")]
    return (weight_key, f"{base}.scales", f"{base}.biases")


def pad_key(sequence):
    """The padding key name CF-6 reserves for one padding run."""
    return f"{PAD_PREFIX}{sequence:0{layout.PAD_SEQUENCE_WIDTH}d}"


def source_key_of(emitted_key):
    """The source key one emitted key came from.

    A quantized module's packed `.weight` is the source `.weight` and its
    `.scales` and `.biases` are the same module. A preserved tensor is its
    own source key, because CF-8 stores it verbatim under its own name.
    """
    for suffix in (".scales", ".biases"):
        if emitted_key.endswith(suffix):
            return f"{emitted_key[: -len(suffix)]}.weight"
    return emitted_key


def emitted_plan(keys):
    """Map every included source key to its emitted tensors.

    Byte lengths come from the dtype and shape, so a quantized module
    contributes a packed weight, a scales and a biases tensor and a
    preserved tensor contributes itself. No byte total is written down.
    """
    plan = {}
    for key in keys:
        if key in PRESERVED_SHAPES:
            dtype, shape = PRESERVED_SHAPES[key]
            plan[key] = ((EmittedTensor(key, nbytes_of(dtype, shape), key),), dtype, shape)
            continue
        entries = []
        for emitted, dtype, shape in (
            (key, "I32", packed_shape(MODULE_WIDTHS)),
            (f"{key[:-len('.weight')]}.scales", "BF16", scales_shape(MODULE_WIDTHS)),
            (f"{key[:-len('.weight')]}.biases", "BF16", scales_shape(MODULE_WIDTHS)),
        ):
            entries.append(EmittedTensor(emitted, nbytes_of(dtype, shape), key))
        plan[key] = (tuple(entries), "I32", packed_shape(MODULE_WIDTHS))
    return plan


def build_source_blob(entries):
    """Return real safetensors bytes for `(name, dtype, shape, payload)`.

    The header is the format's own header and the payload is real
    little-endian bytes, so the byte length a reader would report is the
    length the fixture records.
    """
    header = {}
    blobs = []
    offset = 0
    for name, dtype, shape, payload in sorted(entries, key=lambda item: item[0]):
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(payload)],
        }
        offset += len(payload)
        blobs.append(payload)

    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded + b"".join(blobs)


def stdlib_reader(path):
    """Yield `(name, dtype, shape, payload)` with the standard library.

    The caller injects the reader, exactly as `writer.py` requires. This
    suite injects a standard-library one so no native runtime is loaded
    and no model directory is opened.
    """
    blob = Path(path).read_bytes()
    length = int.from_bytes(blob[:8], "little")
    header = json.loads(blob[8 : 8 + length].decode("utf-8"))
    data = blob[8 + length :]
    for name, value in header.items():
        start, end = value["data_offsets"]
        yield name, value["dtype"], tuple(value["shape"]), data[start:end]


class FixtureTests(unittest.TestCase):
    """The fixture is small, self-cleaning and built from committed names."""

    def setUp(self):
        self.directory = Path(tempfile.mkdtemp(prefix="genie-index-"))
        self.addCleanup(shutil.rmtree, self.directory, ignore_errors=True)

    def test_every_fixture_key_comes_from_the_committed_key_list(self):
        for key in self.fixture_keys():
            with self.subTest(key=key):
                self.assertIn(key, self.committed_keys())

    def test_the_fixture_shards_are_real_files_under_the_size_budget(self):
        paths = self.write_source_shards()
        total = sum(path.stat().st_size for path in paths.values())
        self.assertLessEqual(total, 64 * 1024)
        for name, path in paths.items():
            with self.subTest(source=name):
                self.assertTrue(path.is_file())
                listed = tuple(stdlib_reader(path))
                self.assertTrue(listed, "a written shard reports no tensor")

    def test_the_fixture_writer_reports_the_payload_length_it_wrote(self):
        paths = self.write_source_shards()
        for path in paths.values():
            with self.subTest(source=path.name):
                for name, _, _, payload in stdlib_reader(path):
                    self.assertGreater(len(payload), 0)

    # Fixture helpers shared with the reconciliation suite.

    @staticmethod
    def committed_keys():
        return frozenset(json.loads(KEYS_FIXTURE_PATH.read_text(encoding="utf-8")))

    @classmethod
    def source_one_keys(cls):
        """The 12 layer 58 tensors of the first source file."""
        ordered = sorted(
            key for key in cls.committed_keys() if key.startswith(LAYER_58_PREFIX)
        )
        cut = ordered.index(LAYER_58_SPLIT_LAST_IN_FIRST) + 1
        return tuple(ordered[:cut])

    @classmethod
    def source_two_keys(cls):
        """The 2 layer 58 tensors of the second source file."""
        return tuple(sorted(LAYER_58_IN_SECOND))

    @classmethod
    def fixture_keys(cls):
        keys = list(cls.source_one_keys())
        keys.extend(cls.source_two_keys())
        keys.extend(SOURCE_ONE_EXTRA)
        keys.extend(SOURCE_TWO_EXTRA)
        keys.extend(PRESERVED_SHAPES)
        return tuple(sorted(set(keys)))

    @classmethod
    def excluded_keys(cls):
        """The committed keys the exclusion prefix removes."""
        return tuple(
            sorted(key for key in cls.committed_keys() if key.startswith("mtp."))
        )

    def write_source_shards(self):
        """Write the three source shards and return their paths by name."""
        paths = {}
        for name, keys in (
            (SOURCE_ONE, self.source_one_keys()),
            (SOURCE_TWO, self.source_two_keys()),
            (SOURCE_EXCLUDED, self.excluded_keys()),
        ):
            path = self.directory / name
            path.write_bytes(build_source_blob(self.source_entries(keys)))
            paths[name] = path
        return paths

    @staticmethod
    def source_entries(keys):
        """`(name, dtype, shape, payload)` for each key of one source shard."""
        entries = []
        for key in keys:
            source_dtype, source_shape = (
                PRESERVED_SHAPES[key]
                if key in PRESERVED_SHAPES
                else ("BF16", MODULE_WIDTHS)
            )
            entries.append(
                (
                    key,
                    source_dtype,
                    source_shape,
                    bytes((index % 251) + 1 for index in range(nbytes_of(source_dtype, source_shape))),
                )
            )
        return entries

    def records(self):
        """One `ShardRecord` per included source file."""
        return (
            ShardRecord(
                source=SOURCE_ONE,
                source_sha256=SOURCE_ONE_SHA,
                source_keys=self.source_one_keys(),
                emitted=self.emitted_for(self.source_one_keys()),
            ),
            ShardRecord(
                source=SOURCE_TWO,
                source_sha256=SOURCE_TWO_SHA,
                source_keys=self.source_two_keys(),
                emitted=self.emitted_for(self.source_two_keys()),
            ),
        )

    @staticmethod
    def emitted_for(keys):
        plan = emitted_plan(keys)
        emitted = []
        for key in sorted(keys):
            emitted.extend(plan[key][0])
        return tuple(emitted)


class OutputNameTests(unittest.TestCase):
    """CF-4: the output name is the source stem with the suffix appended."""

    def test_the_precision_suffix_is_appended_before_the_suffix(self):
        self.assertEqual(
            output_name("model-00001-of-00002.safetensors"),
            "model-00001-of-00002-q4g64.safetensors",
        )

    def test_a_source_already_carrying_the_precision_token_is_rejected(self):
        with self.assertRaises(IndexBuildError):
            output_name("model-00001-of-00002-q4g64.safetensors")

    def test_a_name_that_is_not_a_safetensors_file_is_rejected(self):
        for name in ("weights.bin", "model-00001-of-00002", ".safetensors"):
            with self.subTest(name=name), self.assertRaises(IndexBuildError):
                output_name(name)


class ShardMappingTests(FixtureTests):
    """One included source file owns one output file, and no other."""

    def setUp(self):
        super().setUp()
        self.manifest = load_manifest()
        self.classification = classify_keys(
            self.fixture_keys() + self.excluded_keys(), self.manifest
        )
        self.document = build_index(
            self.records(),
            classification=self.classification,
            manifest=self.manifest,
            converter=CONVERTER,
        )

    def test_each_included_source_produces_exactly_one_output(self):
        shards = self.document["metadata"]["source_shards"]
        self.assertEqual(
            sorted(shards),
            [output_name(SOURCE_ONE), output_name(SOURCE_TWO)],
        )

    def test_the_excluded_source_file_produces_no_output(self):
        shards = self.document["metadata"]["source_shards"]
        self.assertNotIn("mtp-bf16-q4g64.safetensors", shards)
        for key in self.excluded_keys():
            self.assertNotIn(key, self.document["weight_map"])

    def test_each_output_records_its_source_file_and_source_hash(self):
        shards = self.document["metadata"]["source_shards"]
        self.assertEqual(
            shards[output_name(SOURCE_ONE)],
            {"source": SOURCE_ONE, "source_sha256": SOURCE_ONE_SHA},
        )
        self.assertEqual(
            shards[output_name(SOURCE_TWO)],
            {"source": SOURCE_TWO, "source_sha256": SOURCE_TWO_SHA},
        )

    def test_layer_58_is_split_twelve_and_two_by_ownership(self):
        first = output_name(SOURCE_ONE)
        second = output_name(SOURCE_TWO)
        in_first = sorted(
            {
                source_key_of(key)
                for key, owner in self.document["weight_map"].items()
                if owner == first and key.startswith(LAYER_58_PREFIX)
            }
        )
        in_second = sorted(
            {
                source_key_of(key)
                for key, owner in self.document["weight_map"].items()
                if owner == second and key.startswith(LAYER_58_PREFIX)
            }
        )
        self.assertEqual(len(in_first), 12)
        self.assertEqual(len(in_second), 2)
        self.assertEqual(in_second, sorted(LAYER_58_IN_SECOND))
        self.assertEqual(len(in_first), 12)
        self.assertIn(LAYER_58_SPLIT_LAST_IN_FIRST, in_first)

    def test_a_quantized_module_keeps_all_three_tensors_in_one_output(self):
        first = output_name(SOURCE_ONE)
        owners = {
            key: owner
            for key, owner in self.document["weight_map"].items()
            if key.startswith(LAYER_58_SPLIT_LAST_IN_FIRST[: -len(".weight")])
        }
        self.assertEqual(len(owners), 3)
        self.assertEqual(set(owners.values()), {first})

    def test_a_tensor_is_emitted_into_exactly_one_output(self):
        self.assertEqual(
            len(self.document["weight_map"]),
            len(set(self.document["weight_map"])),
        )


class IndexMetadataTests(FixtureTests):
    """CF-4 and CF-6: the metadata fields the index must carry."""

    def setUp(self):
        super().setUp()
        self.manifest = load_manifest()
        self.classification = classify_keys(
            self.fixture_keys() + self.excluded_keys(), self.manifest
        )
        self.document = build_index(
            self.records(),
            classification=self.classification,
            manifest=self.manifest,
            converter=CONVERTER,
        )
        self.metadata = self.document["metadata"]

    def test_metadata_carries_every_cf4_field(self):
        for field in (
            "total_size",
            "quantization",
            "converter",
            "manifest_sha256",
            "alignment",
            "alignment_pad_prefix",
            "alignment_pad_bytes",
            "alignment_pad_bytes_total",
            "excluded_keys",
            "source_shards",
        ):
            with self.subTest(field=field):
                self.assertIn(field, self.metadata)

    def test_the_quantization_block_comes_from_the_manifest(self):
        self.assertEqual(
            self.metadata["quantization"],
            {
                "mode": self.manifest.mode,
                "bits": self.manifest.bits,
                "group_size": self.manifest.group_size,
            },
        )

    def test_the_manifest_hash_is_the_manifest_digest(self):
        self.assertEqual(self.metadata["manifest_sha256"], self.manifest.digest)

    def test_the_converter_identity_is_the_one_the_caller_supplied(self):
        self.assertEqual(
            self.metadata["converter"],
            {"name": CONVERTER.name, "version": CONVERTER.version},
        )

    def test_the_alignment_settings_come_from_the_layout(self):
        self.assertEqual(self.metadata["alignment"], ALIGNMENT)
        self.assertEqual(self.metadata["alignment_pad_prefix"], PAD_PREFIX)

    def test_the_excluded_key_set_is_the_real_excluded_set(self):
        self.assertEqual(
            sorted(self.metadata["excluded_keys"]), sorted(self.excluded_keys())
        )

    def test_the_per_file_padding_figures_sum_to_the_recorded_total(self):
        per_file = self.metadata["alignment_pad_bytes"]
        self.assertEqual(
            sum(per_file.values()), self.metadata["alignment_pad_bytes_total"]
        )

    def test_the_per_file_padding_figure_is_keyed_by_output_file(self):
        self.assertEqual(
            sorted(self.metadata["alignment_pad_bytes"]),
            sorted(self.metadata["source_shards"]),
        )

    def test_the_document_holds_a_weight_map_and_a_separate_padding_map(self):
        self.assertIn("weight_map", self.document)
        self.assertIn("padding_map", self.document)

    def test_no_padding_key_is_in_the_weight_map(self):
        for key in self.document["weight_map"]:
            with self.subTest(key=key):
                self.assertFalse(key.startswith(PAD_PREFIX))

    def test_every_padding_key_carries_the_reserved_prefix(self):
        # The padding map is grouped by output file, because the padding
        # sequence is per file and can repeat across files.
        for keys in self.document["padding_map"].values():
            for key in keys:
                with self.subTest(key=key):
                    self.assertTrue(key.startswith(PAD_PREFIX))

    def test_total_size_equals_the_sum_of_real_emitted_bytes(self):
        expected = sum(
            tensor.nbytes for record in self.records() for tensor in record.emitted
        )
        self.assertEqual(self.metadata["total_size"], expected)

    def test_total_size_is_unchanged_when_padding_is_added(self):
        padded = tuple(
            ShardRecord(
                source=record.source,
                source_sha256=record.source_sha256,
                source_keys=record.source_keys,
                emitted=record.emitted,
                pad_keys=record.pad_keys or (pad_key(0),),
                pad_bytes=(record.pad_bytes or 0) + ALIGNMENT,
            )
            for record in self.records()
        )
        document = build_index(
            padded,
            classification=self.classification,
            manifest=self.manifest,
            converter=CONVERTER,
        )
        self.assertEqual(
            document["metadata"]["total_size"], self.metadata["total_size"]
        )
        self.assertGreater(
            document["metadata"]["alignment_pad_bytes_total"],
            self.metadata["alignment_pad_bytes_total"],
        )

    def test_the_index_records_no_path_no_host_and_no_time(self):
        rendered = json.dumps(document_to_json(self.document))
        for token in ("/", "\\", "T00:", "hostname"):
            with self.subTest(token=token):
                self.assertNotIn(token, rendered)


class IndexGuardTests(FixtureTests):
    """CF-4 and CF-7: the inputs this index refuses."""

    def setUp(self):
        super().setUp()
        self.manifest = load_manifest()
        self.classification = classify_keys(
            self.fixture_keys() + self.excluded_keys(), self.manifest
        )

    def build(self, records):
        return build_index(
            records,
            classification=self.classification,
            manifest=self.manifest,
            converter=CONVERTER,
        )

    def replace(self, records, index, **changes):
        record = records[index]
        fields = {
            "source": record.source,
            "source_sha256": record.source_sha256,
            "source_keys": record.source_keys,
            "emitted": record.emitted,
            "pad_keys": record.pad_keys,
            "pad_bytes": record.pad_bytes,
        }
        fields.update(changes)
        rebuilt = list(records)
        rebuilt[index] = ShardRecord(**fields)
        return tuple(rebuilt)

    def test_one_emitted_key_in_two_output_files_is_refused(self):
        records = self.records()
        borrowed = records[0].emitted[0]
        records = self.replace(
            records, 1, emitted=records[1].emitted + (borrowed,)
        )
        with self.assertRaises(IndexBuildError) as caught:
            self.build(records)
        self.assertIn(borrowed.name, str(caught.exception))

    def test_an_emitted_tensor_naming_a_foreign_source_key_is_refused(self):
        records = self.records()
        # A `.scales` tensor of the first source file's module, emitted into
        # the second output. Its own name is emitted nowhere else, and the
        # first output keeps every tensor and every source key, so no
        # duplicate and no dropped key is involved: only the per-key
        # ownership guard can refuse this set.
        moved = next(
            tensor
            for tensor in records[0].emitted
            if tensor.name.endswith(".scales")
        )
        # It moves, rather than being copied, so no emitted name appears
        # twice. The module it belongs to still has its packed weight and
        # its biases in the first output, so no source key is dropped
        # either. Only the per-key ownership guard is left to refuse it.
        records = self.replace(
            records,
            0,
            emitted=tuple(
                tensor for tensor in records[0].emitted if tensor.name != moved.name
            ),
        )
        records = self.replace(records, 1, emitted=records[1].emitted + (moved,))
        with self.assertRaises(IndexBuildError) as caught:
            self.build(records)
        self.assertIn(moved.source_key, str(caught.exception))

    def test_a_source_key_with_no_emitted_tensor_is_refused(self):
        records = self.records()
        dropped = records[0].emitted[0]
        records = self.replace(
            records,
            0,
            emitted=tuple(
                tensor for tensor in records[0].emitted if tensor.name != dropped.name
            ),
        )
        with self.assertRaises(IndexBuildError) as caught:
            self.build(records)
        self.assertIn(dropped.source_key, str(caught.exception))

    def test_an_emitted_tensor_for_an_excluded_key_is_refused(self):
        records = self.records()
        excluded = self.excluded_keys()[0]
        records = self.replace(
            records,
            0,
            source_keys=records[0].source_keys + (excluded,),
            emitted=records[0].emitted
            + (EmittedTensor(excluded, 16, excluded),),
        )
        with self.assertRaises(IndexBuildError) as caught:
            self.build(records)
        self.assertIn(excluded, str(caught.exception))

    def test_a_padding_key_also_emitted_as_a_real_tensor_is_refused(self):
        records = self.records()
        pad = pad_key(0)
        records = self.replace(
            records,
            0,
            emitted=records[0].emitted + (EmittedTensor(pad, ALIGNMENT, pad),),
            pad_keys=(pad,),
            pad_bytes=ALIGNMENT,
        )
        with self.assertRaises(IndexBuildError):
            self.build(records)

    def test_a_negative_padding_figure_is_refused(self):
        records = self.replace(self.records(), 0, pad_bytes=-1)
        with self.assertRaises(IndexBuildError):
            self.build(records)

    def test_padding_bytes_without_a_padding_key_is_refused(self):
        records = self.replace(self.records(), 0, pad_bytes=ALIGNMENT)
        with self.assertRaises(IndexBuildError):
            self.build(records)

    def test_a_source_file_with_no_emitted_tensor_is_refused(self):
        records = self.replace(self.records(), 1, emitted=())
        with self.assertRaises(IndexBuildError):
            self.build(records)

    def test_the_same_source_file_twice_is_refused(self):
        records = self.records()
        with self.assertRaises(IndexBuildError):
            self.build(records + (records[0],))

    def test_a_source_key_in_two_source_files_is_refused(self):
        records = self.records()
        shared = records[0].source_keys[0]
        records = self.replace(
            records,
            1,
            source_keys=records[1].source_keys + (shared,),
            emitted=records[1].emitted
            + tuple(
                EmittedTensor(tensor.name, tensor.nbytes, tensor.source_key)
                for tensor in records[0].emitted
                if tensor.source_key == shared
            ),
        )
        records = self.replace(
            records,
            0,
            emitted=tuple(
                tensor
                for tensor in records[0].emitted
                if tensor.source_key != shared
            ),
        )
        with self.assertRaises(IndexBuildError) as caught:
            self.build(records)
        self.assertIn(shared, str(caught.exception))


class ModuleTests(unittest.TestCase):
    """The new module is imported by its own test, so it is reachable."""

    def test_the_index_module_imports_and_publishes_its_interface(self):
        from convert.convert import index

        for name in (
            "ConverterIdentity",
            "EmittedTensor",
            "IndexBuildError",
            "ShardRecord",
            "build_index",
            "output_name",
        ):
            with self.subTest(name=name):
                self.assertTrue(hasattr(index, name))

    def test_the_module_loads_no_native_runtime(self):
        import sys

        self.assertNotIn("mlx", sys.modules)


def document_to_json(document):
    """The document as a plain JSON-serializable mapping."""
    return json.loads(json.dumps(document))


if __name__ == "__main__":
    unittest.main()
