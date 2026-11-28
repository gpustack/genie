"""The derived emitted specs, stdlib packing/dequant, and refusal paths of the transform.

These tests are pure stdlib arithmetic: no numpy, no MLX, no device and no
file. Calling the stdlib quantizer never loads any native runtime.
"""

import importlib.util
import subprocess
import struct
import sys
import unittest
from pathlib import Path

from convert.convert.quantize import (
    BIASES_SUFFIX,
    PACKED_DTYPE,
    SCALES_DTYPE,
    SCALES_SUFFIX,
    QuantizeError,
    bf16_u16_to_f32,
    dequantize_block_stdlib,
    f32_to_bf16_u16,
    pack_values,
    quantize_block,
    quantize_block_stdlib,
    quantize_payload,
    quantized_specs,
    unpack_values,
)

KEY = "model.language_model.layers.0.mlp.gate_proj.weight"


def _encode_bf16(values: list[float]) -> bytes:
    return struct.pack(f"<{len(values)}H", *(f32_to_bf16_u16(v) for v in values))


class QuantizedSpecsTest(unittest.TestCase):
    """The three emitted specs of one quantized module across 4, 5, 6, and 8 bits."""

    def test_reference_shapes_and_bytes(self):
        # CF-3's measured example: gate_proj at input width 5120 emits
        # a [17408, 640] packed weight and [17408, 80] scales.
        packed, scales, biases = quantized_specs(
            KEY, "BF16", (17408, 5120), group_size=64, bits=4
        )
        self.assertEqual(packed.dtype, PACKED_DTYPE)
        self.assertEqual(packed.shape, (17408, 640))
        self.assertEqual(packed.nbytes, 17408 * 640 * 4)
        self.assertEqual(scales.dtype, SCALES_DTYPE)
        self.assertEqual(scales.shape, (17408, 80))
        self.assertEqual(scales.nbytes, 17408 * 80 * 2)
        self.assertEqual(biases.shape, scales.shape)
        self.assertEqual(biases.nbytes, scales.nbytes)

    def test_q5_q6_and_q8_shapes_and_bytes(self):
        # Q5G64: in_features * 5 / 32 u32 words (64 weights = 10 u32 = 40 bytes).
        p5, s5, b5 = quantized_specs(KEY, "BF16", (16, 128), group_size=64, bits=5)
        self.assertEqual(p5.dtype, PACKED_DTYPE)
        self.assertEqual(p5.shape, (16, 20))
        self.assertEqual(p5.nbytes, 16 * 20 * 4)
        self.assertEqual(s5.shape, (16, 2))
        self.assertEqual(b5.shape, (16, 2))

        # Q6G64: in_features * 3 / 16 u32 words (64 weights = 12 u32 = 48 bytes).
        p6, s6, b6 = quantized_specs(KEY, "BF16", (16, 128), group_size=64, bits=6)
        self.assertEqual(p6.dtype, PACKED_DTYPE)
        self.assertEqual(p6.shape, (16, 24))
        self.assertEqual(p6.nbytes, 16 * 24 * 4)
        self.assertEqual(s6.shape, (16, 2))
        self.assertEqual(b6.shape, (16, 2))

        # Q8G64: in_features / 4 u32 words (64 weights = 16 u32 = 64 bytes).
        p8, s8, b8 = quantized_specs(KEY, "BF16", (16, 128), group_size=64, bits=8)
        self.assertEqual(p8.dtype, PACKED_DTYPE)
        self.assertEqual(p8.shape, (16, 32))
        self.assertEqual(p8.nbytes, 16 * 32 * 4)
        self.assertEqual(s8.shape, (16, 2))
        self.assertEqual(b8.shape, (16, 2))

    def test_emitted_names(self):
        packed, scales, biases = quantized_specs(
            KEY, "BF16", (8, 64), group_size=64, bits=4
        )
        self.assertEqual(packed.name, KEY)
        base = KEY[: -len(".weight")]
        self.assertEqual(scales.name, base + SCALES_SUFFIX)
        self.assertEqual(biases.name, base + BIASES_SUFFIX)

    def test_packing_arithmetic_is_one_word_per_eight_values(self):
        packed, _, _ = quantized_specs(
            KEY, "BF16", (48, 5120), group_size=64, bits=4
        )
        source_bytes = 48 * 5120 * 2
        self.assertEqual(packed.nbytes * 4, source_bytes)

    def test_refuses_a_non_bfloat16_source(self):
        with self.assertRaises(QuantizeError) as caught:
            quantized_specs(KEY, "F32", (8, 64), group_size=64, bits=4)
        self.assertIn("bfloat16", str(caught.exception))

    def test_refuses_a_one_dimensional_source(self):
        with self.assertRaises(QuantizeError) as caught:
            quantized_specs(KEY, "BF16", (96,), group_size=64, bits=4)
        self.assertIn("two-dimensional", str(caught.exception))

    def test_refuses_an_undivisible_input_dimension(self):
        with self.assertRaises(QuantizeError) as caught:
            quantized_specs(KEY, "BF16", (8, 66), group_size=64, bits=4)
        self.assertIn("divisible", str(caught.exception))

    def test_refuses_unsupported_bit_width(self):
        for bad_bits in (2, 3, 7, 16):
            with self.subTest(bits=bad_bits):
                with self.assertRaises(QuantizeError) as caught:
                    quantized_specs(KEY, "BF16", (8, 64), group_size=64, bits=bad_bits)
                self.assertIn("bit", str(caught.exception))


class QuantizePackingRoundtripTest(unittest.TestCase):
    """Bit-exact MLX U32 packing/unpacking and stdlib quantize/dequantize."""

    def test_pack_unpack_roundtrip_for_4_5_6_8_bits(self):
        for bits in (4, 5, 6, 8):
            with self.subTest(bits=bits):
                qmax = (1 << bits) - 1
                values = [(i * 17 + 5) % (qmax + 1) for i in range(64)]
                packed = pack_values(values, bits)
                self.assertEqual(len(packed), (64 * bits) // 8)
                unpacked = unpack_values(packed, 64, bits)
                self.assertEqual(unpacked, values)

    def test_q5_bit_layout_matches_mlx_spec(self):
        # 64 5-bit weights = 320 bits = 40 bytes = 10 little-endian u32 words.
        vals = [(i * 13 + 3) % 32 for i in range(64)]
        packed = pack_values(vals, 5)
        self.assertEqual(len(packed), 40)
        bitstream = int.from_bytes(packed, "little")
        decoded = [(bitstream >> (5 * i)) & 0x1F for i in range(64)]
        self.assertEqual(decoded, vals)
        self.assertEqual(unpack_values(packed, 64, 5), vals)

    def test_q6_bit_layout_matches_mlx_spec(self):
        # Verify exact 4-weight -> 3-byte little-endian bitstream packing:
        # b0 = q0 | ((q1 & 0x3) << 6)
        # b1 = (q1 >> 2) | ((q2 & 0xF) << 4)
        # b2 = (q2 >> 4) | (q3 << 2)
        vals = [63, 62, 61, 60] + [0] * 60
        packed = pack_values(vals, 6)
        self.assertEqual(len(packed), 48)  # 12 u32 words
        self.assertEqual(packed[0], 63 | ((62 & 0x3) << 6))  # 191
        self.assertEqual(packed[1], (62 >> 2) | ((61 & 0xF) << 4))  # 223
        self.assertEqual(packed[2], (61 >> 4) | (60 << 2))  # 243

    def test_q8_bit_layout_matches_mlx_spec(self):
        vals = [i * 3 for i in range(64)]
        packed = pack_values(vals, 8)
        self.assertEqual(len(packed), 64)  # 16 u32 words
        self.assertEqual(list(packed), vals)
        word0 = struct.unpack("<I", packed[:4])[0]
        self.assertEqual(word0, 0 | (3 << 8) | (6 << 16) | (9 << 24))

    def test_stdlib_quantize_dequantize_accuracy_improves_with_bits(self):
        # Deterministic smooth matrix [3, 128]
        values = [((r * 131 + c * 19) % 101 - 50) / 25.0 for r in range(3) for c in range(128)]
        payload = _encode_bf16(values)
        ref = [bf16_u16_to_f32(f32_to_bf16_u16(v)) for v in values]

        errors: dict[int, float] = {}
        mlx_before = "mlx" in sys.modules
        for bits in (4, 5, 6, 8):
            packed, scales, biases = quantize_block(
                payload, (3, 128), group_size=64, bits=bits, backend="stdlib"
            )
            self.assertEqual(len(packed), 3 * ((128 * bits) // 32) * 4)
            self.assertEqual(len(scales), 3 * 2 * 2)
            self.assertEqual(len(biases), 3 * 2 * 2)
            deq = dequantize_block_stdlib(
                packed, scales, biases, (3, 128), group_size=64, bits=bits
            )
            max_err = max(abs(a - b) for a, b in zip(ref, deq))
            errors[bits] = max_err

        # Pure stdlib path must never load MLX.
        self.assertEqual("mlx" in sys.modules, mlx_before)
        # Higher bit-widths strictly reduce maximum reconstruction error.
        self.assertLess(errors[8], errors[6])
        self.assertLess(errors[6], errors[5])
        self.assertLess(errors[5], errors[4])
        self.assertLess(errors[8], 0.03)

    @unittest.skipUnless(
        importlib.util.find_spec("mlx") is not None
        and importlib.util.find_spec("numpy") is not None,
        "mlx and numpy are not installed",
    )
    def test_q5_exact_bit_parity_with_mlx_quantize_and_dequantize(self):
        # Run in an isolated subprocess so importing mlx/numpy never pollutes
        # sys.modules in the light-lane stdlib test runner process.
        tools_dir = str(Path(__file__).resolve().parents[3])
        script = """
import struct
import numpy as np
import mlx.core as mx
from convert.convert.quantize import (
    bf16_u16_to_f32,
    dequantize_block_stdlib,
    f32_to_bf16_u16,
    quantize_block,
    quantize_block_stdlib,
)

# 1. Exact bit-for-bit byte parity (packed, scales, biases) on an exact 5-bit grid
#    [-31, ..., 0] where scale=1.0, bias=-31.0 and 0.0 sits cleanly on the grid.
grid_vals = [float(-31 + ((r * 19 + c * 7) % 32)) for r in range(2) for c in range(128)]
grid_vals[0] = -31.0
grid_vals[1] = 0.0
grid_vals[64] = -31.0
grid_vals[65] = 0.0
grid_vals[128] = -31.0
grid_vals[129] = 0.0
grid_vals[192] = -31.0
grid_vals[193] = 0.0
grid_payload = struct.pack(f"<{len(grid_vals)}H", *(f32_to_bf16_u16(v) for v in grid_vals))
p_std, s_std, b_std = quantize_block_stdlib(grid_payload, (2, 128), group_size=64, bits=5)
p_mlx, s_mlx, b_mlx = quantize_block(grid_payload, (2, 128), group_size=64, bits=5, backend="mlx")
assert p_std == p_mlx, "Q5G64 packed bytes differ between stdlib and mlx.core.quantize"
assert s_std == s_mlx, "Q5G64 scale bytes differ between stdlib and mlx.core.quantize"
assert b_std == b_mlx, "Q5G64 bias bytes differ between stdlib and mlx.core.quantize"

# 2. Exact bit-for-bit dequantization parity in BOTH directions on random BF16 weights.
rng = np.random.default_rng(2026)
arr = rng.normal(0.0, 1.5, (4, 128)).astype(np.float32)
u16s = [f32_to_bf16_u16(float(v)) for v in arr.reshape(-1)]
payload = struct.pack(f"<{len(u16s)}H", *u16s)

# 2a. stdlib quantize -> mlx.core.dequantize vs dequantize_block_stdlib
ps, ss, bs = quantize_block_stdlib(payload, (4, 128), group_size=64, bits=5)
dq_std = dequantize_block_stdlib(ps, ss, bs, (4, 128), group_size=64, bits=5)
pq_mx = mx.array(np.frombuffer(ps, dtype=np.uint32).reshape(4, 20))
sc_mx = mx.array(np.frombuffer(ss, dtype=np.uint16)).view(mx.bfloat16).reshape(4, 2)
bi_mx = mx.array(np.frombuffer(bs, dtype=np.uint16)).view(mx.bfloat16).reshape(4, 2)
dq_mx = mx.dequantize(pq_mx, sc_mx, bi_mx, group_size=64, bits=5, mode="affine")
mx.eval(dq_mx)
dq_mx_list = [float(x) for x in np.array(dq_mx.astype(mx.float32)).reshape(-1)]
assert dq_std == dq_mx_list, "mlx.core.dequantize disagrees with dequantize_block_stdlib on stdlib-packed Q5"

# 2b. mlx.core.quantize -> dequantize_block_stdlib vs mlx.core.dequantize
w_mx = mx.array(np.frombuffer(payload, dtype=np.uint16)).view(mx.bfloat16).reshape(4, 128)
pq2, sc2, bi2 = mx.quantize(w_mx, group_size=64, bits=5, mode="affine")
dq2_mx = mx.dequantize(pq2, sc2, bi2, group_size=64, bits=5, mode="affine")
mx.eval(pq2, sc2, bi2, dq2_mx)
dq2_std = dequantize_block_stdlib(
    np.array(pq2.view(mx.uint8)).tobytes(),
    np.array(sc2.view(mx.uint8)).tobytes(),
    np.array(bi2.view(mx.uint8)).tobytes(),
    (4, 128),
    group_size=64,
    bits=5,
)
dq2_mx_list = [float(x) for x in np.array(dq2_mx.astype(mx.float32)).reshape(-1)]
assert dq2_std == dq2_mx_list, "dequantize_block_stdlib disagrees with mlx.core.dequantize on mlx-packed Q5"
"""
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env={**__import__("os").environ, "PYTHONPATH": tools_dir},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"MLX Q5G64 parity check failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}",
        )

    def test_pre_scales_scales_input_columns_before_quantization(self):
        values = [float((c % 16) - 8) * 0.25 for c in range(64)]
        payload = _encode_bf16(values)
        pre_scales = [2.0] * 64
        packed, scales, biases = quantize_block_stdlib(
            payload, (1, 64), group_size=64, bits=8, pre_scales=pre_scales
        )
        deq = dequantize_block_stdlib(
            packed, scales, biases, (1, 64), group_size=64, bits=8
        )
        for orig, got in zip(values, deq):
            self.assertAlmostEqual(got, orig * 2.0, delta=0.05)


class QuantizePayloadGuardTest(unittest.TestCase):
    """The payload guard runs before any native runtime is loaded."""

    def test_refuses_a_short_payload_without_importing_numpy(self):
        numpy_before = "numpy" in sys.modules
        with self.assertRaises(QuantizeError) as caught:
            quantize_payload(b"\x00" * 10, (8, 64), group_size=64, bits=4)
        self.assertIn("payload holds", str(caught.exception))
        self.assertEqual("numpy" in sys.modules, numpy_before)

    def test_a_block_of_wrong_length_is_refused_the_same_way(self):
        numpy_before = "numpy" in sys.modules
        with self.assertRaises(QuantizeError) as caught:
            quantize_block(b"\x00" * 10, (8, 64), group_size=64, bits=4)
        self.assertIn("payload holds", str(caught.exception))
        self.assertEqual("numpy" in sys.modules, numpy_before)

    def test_a_block_is_refused_an_unsupported_bit_width(self):
        with self.assertRaises(QuantizeError) as caught:
            quantize_block(b"\x00" * 16, (8, 64), group_size=64, bits=3)
        self.assertIn("bit", str(caught.exception))

    def test_a_block_and_a_whole_tensor_share_one_guard(self):
        for call in (quantize_payload, quantize_block):
            with self.subTest(call=call.__name__):
                with self.assertRaises(QuantizeError) as caught:
                    call(b"\x00" * 10, (8, 64), group_size=64, bits=4)
                self.assertIn("payload holds", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
