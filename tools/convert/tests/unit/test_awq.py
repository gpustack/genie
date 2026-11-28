"""Offline AWQ math, scale folding invariance, and end-to-end drive integration.

Pure stdlib tests — verifies AWQ strictly improves activation-weighted
quantization MSE on salient-channel weights, preserves exact algebraic
invariance under RMSNorm scale folding (with both norm_offset=0 and Qwen3.5
norm_offset=1.0), and integrates cleanly through `convert_model`.
"""

import math
import struct
import tempfile
import unittest
from pathlib import Path

from convert.convert.awq import (
    AwqPlan,
    apply_awq_scale_to_bf16_payload,
    compute_awq_scales,
    fold_awq_scales_into_norm,
)
from convert.convert.drive import convert_model
from convert.convert.quantize import bf16_u16_to_f32, f32_to_bf16_u16
from convert.convert.reader import read_header, read_payload
from convert.convert.validate import validate_output

from .test_mixed_precision import _build_mini_vlm_checkpoint


class AwqMathTest(unittest.TestCase):
    def test_awq_reduces_mse_on_salient_activation_channels(self):
        # Construct a [4, 64] weight matrix where channels 0 and 1 have 25x larger
        # activations than the rest, while weight magnitudes span [-1.5, 1.5].
        rows = [
            [
                (0.05 if c in (0, 1) else (((r * 17 + c * 11) % 31) - 15) * 0.1)
                for c in range(64)
            ]
            for r in range(4)
        ]
        act_scales = [25.0 if c in (0, 1) else 0.5 for c in range(64)]

        result = compute_awq_scales(
            rows, act_scales, group_size=64, bits=4, n_grid=20
        )
        self.assertGreater(result.best_alpha, 0.0)
        self.assertLess(result.best_mse, result.baseline_mse)
        # Salient channels get strictly larger scales than non-salient channels.
        self.assertGreater(result.scales[0], result.scales[10])
        self.assertGreater(result.scales[1], result.scales[10])

    def test_norm_scale_folding_is_exact_for_zero_and_qwen3_5_offset(self):
        x_norm = [((i * 13) % 19 - 9) * 0.2 for i in range(64)]
        w_linear = [((i * 7 + 3) % 23 - 11) * 0.1 for i in range(64)]
        scales = [2.5 if i < 4 else 0.75 for i in range(64)]

        for norm_offset in (0.0, 1.0):
            with self.subTest(norm_offset=norm_offset):
                w_norm_stored = [0.1 * ((i % 7) - 3) for i in range(64)]
                # Original forward: sum_i ((w_norm_stored[i] + offset) * x_norm[i]) * w_linear[i]
                orig_out = sum(
                    ((w_norm_stored[i] + norm_offset) * x_norm[i]) * w_linear[i]
                    for i in range(64)
                )

                # Folded forward: norm absorbs 1/s, linear absorbs s.
                w_norm_folded = fold_awq_scales_into_norm(
                    w_norm_stored, scales, norm_offset=norm_offset
                )
                w_linear_folded = [w_linear[i] * scales[i] for i in range(64)]
                folded_out = sum(
                    ((w_norm_folded[i] + norm_offset) * x_norm[i]) * w_linear_folded[i]
                    for i in range(64)
                )
                self.assertTrue(
                    math.isclose(orig_out, folded_out, rel_tol=1e-12, abs_tol=1e-12),
                    f"orig={orig_out} vs folded={folded_out}",
                )

    def test_bf16_payload_scale_roundtrip(self):
        vals = [0.25 * ((i % 5) - 2) for i in range(64)]
        raw = struct.pack("<64H", *(f32_to_bf16_u16(v) for v in vals))
        scales = [2.0] * 64
        folded = apply_awq_scale_to_bf16_payload(
            raw, scales, inverse=True, norm_offset=1.0
        )
        u16s = struct.unpack("<64H", folded)
        for orig, got_u16 in zip(vals, u16s):
            got = bf16_u16_to_f32(got_u16)
            expected = (orig + 1.0) / 2.0 - 1.0
            self.assertAlmostEqual(got, expected, delta=0.01)

    def test_end_to_end_drive_applies_awq_plan_with_zero_residual(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = _build_mini_vlm_checkpoint(root / "src")
            out = root / "out_awq"

            norm_key = "model.language_model.layers.0.input_layernorm.weight"
            proj_key = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"
            scales = tuple(2.0 if i < 8 else 0.8 for i in range(64))
            plan = AwqPlan(
                norm_scales={norm_key: scales},
                weight_scales={proj_key: scales},
                norm_offset=1.0,
                summary={"groups_calibrated": 1, "mean_alpha": 0.5},
            )
            summary = convert_model(
                source,
                out,
                preset="q4",
                method="awq",
                awq_plan=plan,
                quantize_backend="stdlib",
            )
            self.assertEqual(summary["method"], "awq")
            self.assertEqual(summary["awq"]["groups_calibrated"], 1)
            self.assertEqual(validate_output(out), ())

            # Verify the norm tensor bytes were actually folded compared to source!
            src_shard = source / "model-00001-of-00001.safetensors"
            out_shard = out / "model-00001-of-00001-q4g64.safetensors"
            src_h = read_header(src_shard)
            out_h = read_header(out_shard)
            src_norm = bytes(read_payload(src_shard, src_h, src_h.entry(norm_key)))
            out_norm = bytes(read_payload(out_shard, out_h, out_h.entry(norm_key)))
            self.assertNotEqual(src_norm, out_norm)
            self.assertEqual(
                out_norm,
                apply_awq_scale_to_bf16_payload(
                    src_norm, scales, inverse=True, norm_offset=1.0
                ),
            )


    def test_collect_awq_scales_intercepts_norm_class_call_and_refuses_zero_groups(self):
        import sys
        from types import SimpleNamespace
        from unittest import mock
        from convert.convert.awq import AwqError, collect_awq_scales_mlx

        class FakeArray:
            def __init__(self, vals):
                self.vals = vals
                self.shape = (1, len(vals))

            def reshape(self, _shape):
                return self

            def astype(self, _dtype):
                return self

            def __add__(self, other):
                return FakeArray([a + b for a, b in zip(self.vals, other.vals)])

            def __truediv__(self, scalar):
                return FakeArray([a / scalar for a in self.vals])

        class FakeNorm:
            def __call__(self, x):
                return FakeArray([4.0, 1.0, 2.0, 0.5])

        class FakeLayer:
            def __init__(self):
                self.input_layernorm = FakeNorm()
                self.post_attention_layernorm = FakeNorm()

            def __call__(self, x):
                a = self.input_layernorm(x)
                return self.post_attention_layernorm(a)

        class FakeModel:
            def __init__(self):
                self.model = SimpleNamespace(layers=[FakeLayer()])

            def __call__(self, x):
                return self.model.layers[0](x)

            def parameters(self):
                return {}

        class FakeMx:
            int32 = "int32"
            float32 = "float32"

            @staticmethod
            def array(val, dtype=None):
                return val

            @staticmethod
            def abs(arr):
                return FakeArray([abs(v) for v in arr.vals])

            @staticmethod
            def sum(arr, axis=0):
                return arr

            @staticmethod
            def eval(_x):
                return None

            @staticmethod
            def clear_cache():
                return None

        fake_tok = SimpleNamespace(encode=lambda _t: [1, 2, 3])
        fake_mlx_lm = SimpleNamespace(load=lambda _p: (FakeModel(), fake_tok))
        fake_utils = SimpleNamespace(
            tree_flatten=lambda _p: [
                ("model.language_model.layers.0.self_attn.q_proj.weight", object())
            ]
        )
        cfg = {"text_config": {"num_hidden_layers": 1}}
        all_keys = (
            "model.language_model.layers.0.input_layernorm.weight",
            "model.language_model.layers.0.self_attn.q_proj.weight",
        )
        bits_by_key = {all_keys[1]: 4}

        with (
            mock.patch(
                "convert.convert.awq._import_awq_runtime",
                return_value=(None, FakeMx, fake_mlx_lm),
            ),
            mock.patch.dict(sys.modules, {"mlx.utils": fake_utils}),
            mock.patch(
                "convert.convert.awq._awq_grid_search_mlx",
                return_value=([1.5, 0.9, 1.1, 0.8], 0.5),
            ) as grid_mock,
        ):
            plan = collect_awq_scales_mlx(
                Path("/tmp/fake"),
                cfg,
                ["sample text"],
                bits_by_key=bits_by_key,
                all_keys=all_keys,
            )
            self.assertEqual(plan.summary["groups_calibrated"], 1)
            self.assertEqual(plan.summary["mean_alpha"], 0.5)
            self.assertIn(all_keys[0], plan.norm_scales)
            self.assertIn(all_keys[1], plan.weight_scales)
            grid_mock.assert_called_once()

        # If no parameter keys match, collect_awq_scales_mlx must fail loudly (never silent RTN).
        empty_utils = SimpleNamespace(tree_flatten=lambda _p: [])
        with (
            mock.patch(
                "convert.convert.awq._import_awq_runtime",
                return_value=(None, FakeMx, fake_mlx_lm),
            ),
            mock.patch.dict(sys.modules, {"mlx.utils": empty_utils}),
            self.assertRaises(AwqError),
        ):
            collect_awq_scales_mlx(
                Path("/tmp/fake"),
                cfg,
                ["sample text"],
                bits_by_key=bits_by_key,
                all_keys=all_keys,
            )


if __name__ == "__main__":
    unittest.main()
