"""Unit tests for ModelOpt / Thinking Machines NVFP4 exact dequantization.

Runs purely with Python stdlib by default (no native runtime loaded into the
test process) and verifies exact FP4 E2M1 + FP8 E4M3FN + outer-scale math,
2D & 3D MoE layouts, round-trip accuracy, both naming conventions, stdlib vs
NumPy parity, and negative-control rejections.
"""

import importlib.util
import math
import os
import struct
import subprocess
import sys
import unittest
from pathlib import Path

from convert.convert.nvfp4 import (
    DEFAULT_OUTER_SCALE_DENOMINATOR,
    E2M1_LUT,
    FP8_E4M3_LUT,
    Nvfp4Error,
    compute_outer_scales,
    decode_float_metadata,
    dequantize_nvfp4_to_bf16,
    dequantize_nvfp4_to_f32,
    dequantize_nvfp4_values,
    e2m1_nibble_to_f32,
    encode_nvfp4,
    f32_to_e2m1_nibble,
    f32_to_fp8_e4m3,
    fp8_e4m3_to_f32,
    resolve_nvfp4_companion_keys,
)
from convert.convert.quantize import bf16_u16_to_f32, f32_to_bf16_u16


class Fp4AndFp8ScalarTablesTest(unittest.TestCase):
    """Exact OCP FP4 E2M1 and FP8 E4M3FN scalar decode/encode tables."""

    def test_e2m1_all_16_nibbles_match_spec(self):
        expected = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ]
        self.assertEqual(len(E2M1_LUT), 16)
        for nib, want in enumerate(expected):
            got = e2m1_nibble_to_f32(nib)
            self.assertEqual(got, want)
            self.assertEqual(math.copysign(1.0, got), math.copysign(1.0, want))
            # Exact representable values round-trip cleanly.
            if nib != 8:  # -0.0 maps to 0x8 as well
                self.assertEqual(f32_to_e2m1_nibble(want), nib)

    def test_fp8_e4m3_golden_zeros_subnormals_normals_and_nan(self):
        # Zeros
        self.assertEqual(fp8_e4m3_to_f32(0x00), 0.0)
        self.assertEqual(math.copysign(1.0, fp8_e4m3_to_f32(0x00)), 1.0)
        self.assertEqual(fp8_e4m3_to_f32(0x80), 0.0)
        self.assertEqual(math.copysign(1.0, fp8_e4m3_to_f32(0x80)), -1.0)

        # Positive & negative subnormals: exp=0, man=1..7 -> ±man / 512
        for man in range(1, 8):
            self.assertEqual(fp8_e4m3_to_f32(man), man / 512.0)
            self.assertEqual(fp8_e4m3_to_f32(0x80 | man), -man / 512.0)

        # Smallest normal (exp=1, man=0): 2^-6 = 1/64 = 8/512
        self.assertEqual(fp8_e4m3_to_f32(0x08), 1.0 / 64.0)
        # 1.0 (exp=7, man=0 -> 0x38) and -1.0 (0xB8)
        self.assertEqual(fp8_e4m3_to_f32(0x38), 1.0)
        self.assertEqual(fp8_e4m3_to_f32(0xB8), -1.0)
        # 1.5 (exp=7, man=4 -> 0x3C) and 2.0 (exp=8, man=0 -> 0x40)
        self.assertEqual(fp8_e4m3_to_f32(0x3C), 1.5)
        self.assertEqual(fp8_e4m3_to_f32(0x40), 2.0)
        # Max finite magnitude: exp=15, man=6 -> (1 + 6/8) * 2^8 = 448.0
        self.assertEqual(fp8_e4m3_to_f32(0x7E), 448.0)
        self.assertEqual(fp8_e4m3_to_f32(0xFE), -448.0)

        # NaN encodings (no infinities in E4M3FN)
        self.assertTrue(math.isnan(fp8_e4m3_to_f32(0x7F)))
        self.assertTrue(math.isnan(fp8_e4m3_to_f32(0xFF)))

        # Every finite positive code round-trips through f32_to_fp8_e4m3.
        for code in range(0x7F):
            self.assertEqual(f32_to_fp8_e4m3(FP8_E4M3_LUT[code]), code)

    def test_scalar_helpers_reject_out_of_range(self):
        for bad in (-1, 256, True):
            with self.assertRaises(Nvfp4Error):
                fp8_e4m3_to_f32(bad)
        for bad in (-1, 16, False):
            with self.assertRaises(Nvfp4Error):
                e2m1_nibble_to_f32(bad)


class Nvfp4DequantGoldenTest(unittest.TestCase):
    """Golden-value and round-trip tests for 2D and 3D NVFP4 dequantization."""

    def test_2d_golden_values_with_subnormal_and_negative_nibbles(self):
        # 1 row, 16 elements = 8 packed bytes = 1 FP8 E4M3 scale byte.
        # Pair nibbles (low=even, high=odd): cover all 16 E2M1 codes.
        packed = bytes((2 * k) | ((2 * k + 1) << 4) for k in range(8))
        # Subnormal FP8 scale byte 0x04 -> 4/512 = 1/128; amax=2688, denom=2688 -> outer=1.0
        scale = bytes([0x04])
        got = dequantize_nvfp4_values(
            packed,
            scale,
            (1, 8),
            amax=DEFAULT_OUTER_SCALE_DENOMINATOR,
            outer_scale_denominator=DEFAULT_OUTER_SCALE_DENOMINATOR,
            backend="stdlib",
        )
        expected = [E2M1_LUT[i] * (4.0 / 512.0) for i in range(16)]
        self.assertEqual(got, expected)

    def test_amax_over_outer_scale_denominator_matches_weight_scale_2(self):
        # 2 rows, 32 elements (16 packed bytes/row, 2 scale bytes/row).
        packed = bytes(((i * 5 + 3) & 0xFF) for i in range(2 * 16))
        # Scales: [1.0 (0x38), 0.5 (0x30), 2.0 (0x40), 7/512 (0x07)]
        scales = bytes([0x38, 0x30, 0x40, 0x07])
        amax = 1344.0
        denom = 2688.0  # outer_scale = 0.5

        via_amax = dequantize_nvfp4_values(
            packed,
            scales,
            (2, 16),
            amax=amax,
            outer_scale_denominator=denom,
            backend="stdlib",
        )
        via_default_denom = dequantize_nvfp4_values(
            packed, scales, (2, 16), amax=amax, backend="stdlib"
        )
        via_scale2 = dequantize_nvfp4_values(
            packed, scales, (2, 16), weight_scale_2=0.5, backend="stdlib"
        )
        self.assertEqual(via_amax, via_default_denom)
        self.assertEqual(via_amax, via_scale2)

        # Custom non-default outer_scale_denominator (e.g. 1344.0 -> outer_scale = 1.0)
        via_custom = dequantize_nvfp4_values(
            packed,
            scales,
            (2, 16),
            amax=amax,
            outer_scale_denominator=1344.0,
            backend="stdlib",
        )
        self.assertEqual(via_custom, [v * 2.0 for v in via_amax])

    def test_3d_moe_expert_tensor_uses_per_expert_amax(self):
        # Shape [3 experts, 2 rows, 16 cols] -> packed [3, 2, 8], scales [3, 2, 1].
        # Every byte = 0x52 -> low nibble 2 (+1.0), high nibble 5 (-?, no: 5 is +3.0; 0xA2 -> +1.0, -1.0).
        packed = bytes([0xA2] * (3 * 2 * 8))  # even=+1.0, odd=-1.0
        # Sub-block scales: expert 0 -> [1.0, 2.0], expert 1 -> [0.5, 1.5], expert 2 -> [4.0, 0.25]
        scales = bytes([
            f32_to_fp8_e4m3(1.0), f32_to_fp8_e4m3(2.0),
            f32_to_fp8_e4m3(0.5), f32_to_fp8_e4m3(1.5),
            f32_to_fp8_e4m3(4.0), f32_to_fp8_e4m3(0.25),
        ])
        amaxes = [2688.0, 5376.0, 672.0]  # outer scales: [1.0, 2.0, 0.25]

        vals = dequantize_nvfp4_values(
            packed, scales, (3, 2, 8), amax=amaxes, backend="stdlib"
        )
        self.assertEqual(len(vals), 3 * 2 * 16)

        expected_row_scales = [
            1.0 * 1.0, 2.0 * 1.0,
            0.5 * 2.0, 1.5 * 2.0,
            4.0 * 0.25, 0.25 * 0.25,
        ]
        for row_idx, r_scale in enumerate(expected_row_scales):
            row = vals[row_idx * 16 : (row_idx + 1) * 16]
            expected_row = [r_scale if c % 2 == 0 else -r_scale for c in range(16)]
            self.assertEqual(row, expected_row)

        # F32 and BF16 byte helpers agree with values.
        f32_bytes = dequantize_nvfp4_to_f32(
            packed, scales, (3, 2, 8), amax=amaxes, backend="stdlib"
        )
        self.assertEqual(list(struct.unpack(f"<{len(vals)}f", f32_bytes)), vals)

        bf16_bytes = dequantize_nvfp4_to_bf16(
            packed, scales, (3, 2, 8), amax=amaxes, backend="stdlib"
        )
        bf16_u16 = struct.unpack(f"<{len(vals)}H", bf16_bytes)
        self.assertEqual(
            [bf16_u16_to_f32(u) for u in bf16_u16],
            [bf16_u16_to_f32(f32_to_bf16_u16(v)) for v in vals],
        )

    def test_encode_decode_roundtrip_3d_exact_and_smooth(self):
        # Exact values on E2M1 grid scaled per expert.
        shape = (2, 4, 64)
        e0_grid = [E2M1_LUT[(r * 7 + c) % 16] * 0.25 for r in range(4) for c in range(64)]
        e1_grid = [E2M1_LUT[(r * 3 + c * 5) % 16] * 2.0 for r in range(4) for c in range(64)]
        # Ensure max in each expert hits exact representable amax cleanly.
        values = e0_grid + e1_grid

        packed, scales, amaxes = encode_nvfp4(values, shape)
        self.assertEqual(len(packed), 2 * 4 * 32)
        self.assertEqual(len(scales), 2 * 4 * 4)
        self.assertEqual(len(amaxes), 2)

        recovered = dequantize_nvfp4_values(
            packed, scales, (2, 4, 32), amax=amaxes, backend="stdlib"
        )
        # Allow small E4M3 rounding of sub-block scale (<= 6.5% relative error).
        for orig, got in zip(values, recovered):
            if orig == 0.0:
                self.assertEqual(got, 0.0)
            else:
                self.assertAlmostEqual(got, orig, delta=abs(orig) * 0.07 + 1e-5)

    def test_decode_float_metadata_supports_f32_bf16_f16(self):
        f32_raw = struct.pack("<2f", 1.5, -2.25)
        self.assertEqual(decode_float_metadata(f32_raw, "F32", "amax"), (1.5, -2.25))
        bf16_raw = struct.pack("<2H", f32_to_bf16_u16(1.5), f32_to_bf16_u16(-2.25))
        self.assertEqual(decode_float_metadata(bf16_raw, "BF16", "amax"), (1.5, -2.25))
        f16_raw = struct.pack("<2e", 1.5, -2.25)
        self.assertEqual(decode_float_metadata(f16_raw, "F16", "amax"), (1.5, -2.25))
        with self.assertRaises(Nvfp4Error):
            decode_float_metadata(b"\x00\x00", "I32", "amax")

    def test_companion_key_resolution_both_conventions(self):
        w = "model.llm.layers.0.mlp.experts.w13_weight"
        tm = resolve_nvfp4_companion_keys(
            w,
            {
                w,
                f"{w}_scale",
                f"{w}_amax",
                f"{w}_outer_scale_denominator",
            },
        )
        self.assertEqual(tm.scale_key, f"{w}_scale")
        self.assertEqual(tm.amax_key, f"{w}_amax")
        self.assertEqual(tm.denom_key, f"{w}_outer_scale_denominator")
        self.assertIsNone(tm.scale_2_key)

        mo = resolve_nvfp4_companion_keys(w, {w, f"{w}_scale", f"{w}_scale_2"})
        self.assertEqual(mo.scale_key, f"{w}_scale")
        self.assertEqual(mo.scale_2_key, f"{w}_scale_2")
        self.assertIsNone(mo.amax_key)

        with self.assertRaises(Nvfp4Error):
            resolve_nvfp4_companion_keys(w, {w, f"{w}_amax"})  # missing _scale
        with self.assertRaises(Nvfp4Error):
            resolve_nvfp4_companion_keys(w, {w, f"{w}_scale"})  # missing outer scale
        with self.assertRaises(Nvfp4Error):
            resolve_nvfp4_companion_keys(
                w, {w, f"{w}_scale", f"{w}_amax", f"{w}_scale_2"}
            )  # ambiguous

    def test_malformed_shapes_lengths_and_scales_are_rejected(self):
        # 1D and 4D shapes rejected
        with self.assertRaises(Nvfp4Error):
            dequantize_nvfp4_values(b"\x00" * 8, b"\x38", (8,), backend="stdlib")
        with self.assertRaises(Nvfp4Error):
            dequantize_nvfp4_values(b"\x00" * 8, b"\x38", (1, 1, 1, 8), backend="stdlib")
        # Packed input dim not divisible by 8 (16 unpacked elements)
        with self.assertRaises(Nvfp4Error):
            dequantize_nvfp4_values(b"\x00" * 6, b"\x38", (1, 6), backend="stdlib")
        # Wrong packed / scale byte lengths
        with self.assertRaises(Nvfp4Error):
            dequantize_nvfp4_values(b"\x00" * 7, b"\x38", (1, 8), backend="stdlib")
        with self.assertRaises(Nvfp4Error):
            dequantize_nvfp4_values(b"\x00" * 8, b"\x38\x38", (1, 8), backend="stdlib")
        # FP8 E4M3 NaN scale byte rejected
        with self.assertRaises(Nvfp4Error):
            dequantize_nvfp4_values(b"\x00" * 8, b"\x7F", (1, 8), backend="stdlib")
        # Zero denominator / mismatched slice count / non-finite amax rejected
        with self.assertRaises(Nvfp4Error):
            compute_outer_scales(num_slices=2, amax=[1.0, 2.0], outer_scale_denominator=0.0)
        with self.assertRaises(Nvfp4Error):
            compute_outer_scales(num_slices=3, amax=[1.0, 2.0])
        with self.assertRaises(Nvfp4Error):
            compute_outer_scales(num_slices=1, amax=float("inf"))

    @unittest.skipUnless(
        importlib.util.find_spec("numpy") is not None,
        "numpy is not installed",
    )
    def test_stdlib_and_numpy_backends_are_bit_identical(self):
        # Isolate numpy import in a subprocess to keep light-lane sys.modules clean.
        tools_dir = str(Path(__file__).resolve().parents[3])
        script = """
from convert.convert.nvfp4 import (
    dequantize_nvfp4_to_bf16,
    dequantize_nvfp4_to_f32,
    dequantize_nvfp4_values,
)

# [4 experts, 3 rows, 32 packed bytes = 64 cols]
packed = bytes(((i * 41 + 17) & 0xFF) for i in range(4 * 3 * 32))
# Avoid 0x7F/0xFF NaN scale bytes, exercise subnormals, normals, negative scales.
scales = bytes((((i * 19 + 1) % 126) | (0x80 if i % 7 == 0 else 0)) for i in range(4 * 3 * 4))
amaxes = [12.5, 0.03125, 2688.0, 512.25]

f32_std = dequantize_nvfp4_to_f32(packed, scales, (4, 3, 32), amax=amaxes, backend="stdlib")
f32_np = dequantize_nvfp4_to_f32(packed, scales, (4, 3, 32), amax=amaxes, backend="numpy")
assert f32_std == f32_np, "F32 bytes differ between stdlib and numpy NVFP4 backends"

bf16_std = dequantize_nvfp4_to_bf16(packed, scales, (4, 3, 32), amax=amaxes, backend="stdlib")
bf16_np = dequantize_nvfp4_to_bf16(packed, scales, (4, 3, 32), amax=amaxes, backend="numpy")
assert bf16_std == bf16_np, "BF16 bytes differ between stdlib and numpy NVFP4 backends"

vals_std = dequantize_nvfp4_values(packed, scales, (4, 3, 32), amax=amaxes, backend="stdlib")
vals_np = dequantize_nvfp4_values(packed, scales, (4, 3, 32), amax=amaxes, backend="numpy")
assert vals_std == vals_np, "Float lists differ between stdlib and numpy NVFP4 backends"
"""
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env={**os.environ, "PYTHONPATH": tools_dir},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"NVFP4 numpy parity failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}",
        )


if __name__ == "__main__":
    unittest.main()
