"""The shard emit plan: ordering, roles, and the header/index agreement.

These tests fabricate headers in memory. Each case builds a header
holding exactly the keys its shard owns, because a header entry the
source index does not assign to the shard is refused. They open no file
and read no tensor payload.
"""

import unittest

from convert.convert.classify import Classification, classify_keys
from convert.convert.drive import DriveError, plan_shard
from convert.convert.manifest import load as load_manifest
from convert.convert.reader import HeaderEntry, SourceHeader

# (name, dtype, shape, nbytes) for every key the fabricated index owns.
CATALOG = {
    "lm_head.weight": ("BF16", (4, 64), 512),
    "model.language_model.layers.0.input_layernorm.weight": ("BF16", (64,), 128),
    "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": (
        "BF16",
        (12, 64),
        1536,
    ),
    "model.visual.patch_embed.weight": ("BF16", (4, 8), 64),
    "mtp.layers.0.fc.weight": ("BF16", (4, 4), 32),
}

KEYS = tuple(sorted(CATALOG))


def header_for(names) -> SourceHeader:
    """Build a header holding exactly `names`, packed in sorted order."""
    offset = 0
    built = []
    for name in sorted(names):
        dtype, shape, nbytes = CATALOG[name]
        built.append(
            HeaderEntry(
                name=name,
                dtype=dtype,
                shape=shape,
                relative_start=offset,
                relative_end=offset + nbytes,
                nbytes=nbytes,
            )
        )
        offset += nbytes
    return SourceHeader(entries=tuple(built), header_length=64)


def classification() -> Classification:
    return classify_keys(KEYS, load_manifest())


class PlanShardTest(unittest.TestCase):
    """One shard's plan follows the sorted keys and the fixed roles."""

    def setUp(self):
        self.classification = classification()
        self.manifest = load_manifest()

    def test_plan_orders_keys_and_roles(self):
        owned = (
            "lm_head.weight",
            "model.language_model.layers.0.input_layernorm.weight",
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
        )
        plan, emitted = plan_shard(
            header_for(owned), owned, self.classification, self.manifest
        )
        roles = [(item.spec.name, item.role) for item in plan]
        self.assertEqual(
            roles,
            [
                ("lm_head.weight", "packed"),
                ("lm_head.scales", "scales"),
                ("lm_head.biases", "biases"),
                (
                    "model.language_model.layers.0.input_layernorm.weight",
                    "verbatim",
                ),
                (
                    "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
                    "packed",
                ),
                (
                    "model.language_model.layers.0.linear_attn.in_proj_qkv.scales",
                    "scales",
                ),
                (
                    "model.language_model.layers.0.linear_attn.in_proj_qkv.biases",
                    "biases",
                ),
            ],
        )
        # Every emitted tensor names the source key that produced it,
        # and the emitted bytes equal the catalog's plan bytes.
        for tensor in emitted:
            self.assertIn(tensor.source_key, owned)
        self.assertEqual(
            sum(tensor.nbytes for tensor in emitted),
            sum(item.spec.nbytes for item in plan),
        )

    def test_excluded_keys_take_no_part(self):
        owned = ("mtp.layers.0.fc.weight", "model.visual.patch_embed.weight")
        plan, emitted = plan_shard(
            header_for(owned), owned, self.classification, self.manifest
        )
        names = [item.spec.name for item in plan]
        self.assertEqual(names, ["model.visual.patch_embed.weight"])
        self.assertEqual([tensor.name for tensor in emitted], names)

    def test_refuses_a_key_absent_from_the_header(self):
        header = header_for(
            ("model.language_model.layers.0.input_layernorm.weight",)
        )
        with self.assertRaises(DriveError) as caught:
            plan_shard(
                header,
                ("model.language_model.norm.weight",),
                self.classification,
                self.manifest,
            )
        self.assertIn("absent from its header", str(caught.exception))

    def test_refuses_a_header_key_outside_the_weight_map(self):
        header = header_for(
            (
                "lm_head.weight",
                "model.visual.patch_embed.weight",
            )
        )
        # Drop the visual key from the shard's owned set, so the header
        # holds one key the weight_map never assigned to this shard.
        owned = ("lm_head.weight",)
        forged = SourceHeader(
            entries=header.entries, header_length=header.header_length
        )
        with self.assertRaises(DriveError) as caught:
            plan_shard(forged, owned, self.classification, self.manifest)
        self.assertIn("not in the source index weight_map", str(caught.exception))

    def test_refuses_a_key_of_no_class(self):
        owned = ("model.visual.patch_embed.weight",)
        # An empty classification assigns the key to no bucket, so the
        # plan refuses it instead of silently defaulting.
        with self.assertRaises(DriveError) as caught:
            plan_shard(
                header_for(owned),
                owned,
                Classification(),
                self.manifest,
            )
        self.assertIn("belongs to no class", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
