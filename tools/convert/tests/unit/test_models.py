"""Unit tests for the `convert.models` architecture adapter registry and dispatch."""

import importlib
import unittest

from convert.convert.models import (
    CLOVER,
    COHERE_ASR_V2,
    INKLING2,
    MINICPM5,
    MISTRAL_LARGE5,
    MODEL_ADAPTERS,
    MUSE_GLIMMER,
    QWEN3_5,
    QWEN4,
    ConfigError,
    resolve_model_adapter,
    resolve_model_adapter_by_type,
)


class ModelAdapterRegistryTest(unittest.TestCase):
    def test_registry_contains_all_eight_architectures_symmetrically(self):
        self.assertEqual(
            MODEL_ADAPTERS,
            (
                QWEN3_5,
                INKLING2,
                MINICPM5,
                QWEN4,
                CLOVER,
                COHERE_ASR_V2,
                MUSE_GLIMMER,
                MISTRAL_LARGE5,
            ),
        )
        self.assertEqual(
            [adapter.name for adapter in MODEL_ADAPTERS],
            [
                "qwen3_5",
                "inkling2",
                "minicpm5",
                "qwen4",
                "clover",
                "cohere_asr_v2",
                "muse_glimmer",
                "mistral_large5",
            ],
        )
        for adapter in MODEL_ADAPTERS:
            with self.subTest(adapter=adapter.name):
                self.assertTrue(
                    adapter.manifest_path.is_file(),
                    f"manifest missing for {adapter.name}: {adapter.manifest_path}",
                )
                self.assertTrue(adapter.crate_path.startswith("crates/models/"))

    def test_resolve_model_adapter_by_architecture_and_model_type(self):
        cases = (
            (
                {
                    "architectures": ["Qwen3_5ForConditionalGeneration"],
                    "model_type": "qwen3_5",
                },
                QWEN3_5,
            ),
            (
                {
                    "architectures": ["Qwen3_5ForCausalLM"],
                    "model_type": "qwen3_5_text",
                },
                QWEN3_5,
            ),
            ({"model_type": "qwen3_5"}, QWEN3_5),
            (
                {
                    "architectures": ["Inkling2LoopForConditionalGeneration"],
                    "model_type": "inkling2_loop",
                },
                INKLING2,
            ),
            ({"model_type": "inkling2_loop"}, INKLING2),
            (
                {
                    "architectures": ["MiniCPM5MoEForCausalLM"],
                    "model_type": "minicpm5_moe",
                },
                MINICPM5,
            ),
            ({"model_type": "minicpm5_moe"}, MINICPM5),
            (
                {
                    "architectures": ["Qwen4MoeForConditionalGeneration"],
                    "model_type": "qwen4_moe",
                },
                QWEN4,
            ),
            (
                {
                    "architectures": ["Qwen4MoeForCausalLM"],
                    "model_type": "qwen4_moe_text",
                },
                QWEN4,
            ),
            ({"model_type": "qwen4_moe"}, QWEN4),
            ({"model_type": "qwen4_moe_text"}, QWEN4),
            (
                {
                    "architectures": ["CloverMoeModelLM"],
                    "model_type": "clover_moe",
                },
                CLOVER,
            ),
            ({"model_type": "clover_moe"}, CLOVER),
            (
                {
                    "architectures": ["CohereAsrV2ForConditionalGeneration"],
                    "model_type": "cohere_asr_v2",
                },
                COHERE_ASR_V2,
            ),
            ({"model_type": "cohere_asr_v2"}, COHERE_ASR_V2),
            (
                {
                    "architectures": ["MuseGlimmerForConditionalGeneration"],
                    "model_type": "muse_glimmer",
                },
                MUSE_GLIMMER,
            ),
            ({"model_type": "muse_glimmer"}, MUSE_GLIMMER),
            (
                {
                    "architectures": ["MistralLarge5ForConditionalGeneration"],
                    "model_type": "mistral_large5",
                },
                MISTRAL_LARGE5,
            ),
            (
                {
                    "architectures": ["MistralLarge5ForCausalLM"],
                    "model_type": "mistral_large5",
                },
                MISTRAL_LARGE5,
            ),
            ({"model_type": "mistral_large5"}, MISTRAL_LARGE5),
        )
        for config, expected in cases:
            with self.subTest(config=config):
                resolved = resolve_model_adapter(config)
                self.assertIs(resolved, expected)
                self.assertTrue(expected.matches_config(config))

    def test_resolve_model_adapter_rejects_unknown_architectures_cleanly(self):
        invalid_configs = (
            {"architectures": ["LlamaForCausalLM"], "model_type": "llama"},
            {"architectures": ["UnknownArch"], "model_type": "qwen3_5"},
            {"architectures": []},
            {"model_type": "unknown_model"},
            {},
            "not-a-dict",
        )
        for bad in invalid_configs:
            with self.subTest(config=bad):
                with self.assertRaises(ConfigError):
                    resolve_model_adapter(bad)  # type: ignore[arg-type]

    def test_resolve_model_adapter_by_type_returns_none_for_unknown(self):
        self.assertIs(resolve_model_adapter_by_type("qwen3_5"), QWEN3_5)
        self.assertIs(resolve_model_adapter_by_type("qwen3_5_text"), QWEN3_5)
        self.assertIs(resolve_model_adapter_by_type("inkling2_loop"), INKLING2)
        self.assertIs(resolve_model_adapter_by_type("minicpm5_moe"), MINICPM5)
        self.assertIs(resolve_model_adapter_by_type("qwen4_moe"), QWEN4)
        self.assertIs(resolve_model_adapter_by_type("qwen4_moe_text"), QWEN4)
        self.assertIs(resolve_model_adapter_by_type("clover_moe"), CLOVER)
        self.assertIs(resolve_model_adapter_by_type("cohere_asr_v2"), COHERE_ASR_V2)
        self.assertIs(resolve_model_adapter_by_type("muse_glimmer"), MUSE_GLIMMER)
        self.assertIs(resolve_model_adapter_by_type("mistral_large5"), MISTRAL_LARGE5)
        self.assertIsNone(resolve_model_adapter_by_type("muse_glimmer_text"))
        self.assertIsNone(resolve_model_adapter_by_type("unknown"))
        self.assertIsNone(resolve_model_adapter_by_type(None))

    def test_top_level_qwen4_module_is_removed(self):
        with self.assertRaises(ModuleNotFoundError):
            importlib.import_module("convert.convert.qwen4")


if __name__ == "__main__":
    unittest.main()
