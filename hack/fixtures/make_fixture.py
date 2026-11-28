"""Build a tiny Qwen3.5 text model in the S03 affine Q4 group-64 format.

The engine reads exactly the format genie-convert emits: one output shard per
source shard, a packed U32 `.weight` beside BF16 `.scales` and `.biases`,
64-byte alignment with explicit U8 padding entries, and an index document with
`metadata`, `weight_map` and `padding_map`.

The point is an end-to-end fixture the Rust engine can run and a reference can
check. Nothing here is shipped and nothing here is part of the engine.

Usage:
    python make_fixture.py <output-directory>
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

ALIGNMENT = 64
PAD_PREFIX = "__genie_align_"
GROUP_SIZE = 64
BITS = 4

HIDDEN = 128
INTERMEDIATE = 256
LAYERS = 4
FULL_ATTENTION_INTERVAL = 4
HEADS = 4
HEAD_DIM = 32
KV_HEADS = 2
NUM_K_HEADS = 2
KEY_HEAD_DIM = 16
NUM_V_HEADS = 4
VALUE_HEAD_DIM = 16
CONV_KERNEL = 4
VOCAB = 512
ROPE_THETA = 10000.0
PARTIAL_ROTARY = 0.5
RMS_EPS = 1e-6

KEY_DIM = NUM_K_HEADS * KEY_HEAD_DIM
VALUE_DIM = NUM_V_HEADS * VALUE_HEAD_DIM
CONV_DIM = KEY_DIM * 2 + VALUE_DIM
ROTARY_DIM = int(HEAD_DIM * PARTIAL_ROTARY)

DTYPE_BYTES = {"BF16": 2, "F32": 4, "U32": 4, "U8": 1}


def bf16(array: np.ndarray) -> np.ndarray:
    """Round a float32 array to bfloat16 bits."""
    bits = np.ascontiguousarray(array, dtype=np.float32).view(np.uint32)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    return rounded.astype(np.uint16)


def quantize(weight: np.ndarray) -> dict[str, tuple[str, list[int], bytes]]:
    """Quantize one 2D weight with MLX affine 4-bit group 64."""
    packed, scales, biases = mx.quantize(
        mx.array(weight.astype(np.float32)),
        group_size=GROUP_SIZE,
        bits=BITS,
        mode="affine",
    )
    mx.eval(packed, scales, biases)
    return {
        "weight": ("U32", list(packed.shape), np.array(packed, copy=True).tobytes()),
        "scales": (
            "BF16",
            list(scales.shape),
            bf16(np.array(scales, copy=True)).tobytes(),
        ),
        "biases": (
            "BF16",
            list(biases.shape),
            bf16(np.array(biases, copy=True)).tobytes(),
        ),
    }


def build_tensors() -> list[tuple[str, str, list[int], bytes]]:
    """Return every emitted tensor as (name, dtype, shape, payload), in key order."""
    rng = np.random.default_rng(20261014)

    def dense(rows: int, cols: int, scale: float = 0.05) -> np.ndarray:
        return (rng.standard_normal((rows, cols)) * scale).astype(np.float32)

    def ones(size: int) -> np.ndarray:
        return np.ones(size, dtype=np.float32)

    entries: list[tuple[str, str, list[int], bytes]] = []
    prefix = "model.language_model"

    def preserved(name: str, array: np.ndarray) -> None:
        entries.append((name, "BF16", list(array.shape), bf16(array).tobytes()))

    def quantized(name: str, array: np.ndarray) -> None:
        # The packed weight keeps the source `.weight` name; the scales and
        # biases take its place. This is what the converter emits.
        base = name[: -len(".weight")]
        for suffix, (dtype, shape, payload) in quantize(array).items():
            emitted = name if suffix == "weight" else f"{base}.{suffix}"
            entries.append((emitted, dtype, shape, payload))

    # The converter quantizes the embedding like every other 2-D weight.
    quantized(f"{prefix}.embed_tokens.weight", dense(VOCAB, HIDDEN, 0.1))

    for layer in range(LAYERS):
        root = f"{prefix}.layers.{layer}"
        preserved(f"{root}.input_layernorm.weight", ones(HIDDEN))
        preserved(f"{root}.post_attention_layernorm.weight", ones(HIDDEN))
        quantized(f"{root}.mlp.gate_proj.weight", dense(INTERMEDIATE, HIDDEN))
        quantized(f"{root}.mlp.up_proj.weight", dense(INTERMEDIATE, HIDDEN))
        quantized(f"{root}.mlp.down_proj.weight", dense(HIDDEN, INTERMEDIATE))

        if (layer + 1) % FULL_ATTENTION_INTERVAL != 0:
            attn = f"{root}.linear_attn"
            quantized(f"{attn}.in_proj_qkv.weight", dense(CONV_DIM, HIDDEN))
            quantized(f"{attn}.in_proj_z.weight", dense(VALUE_DIM, HIDDEN))
            quantized(f"{attn}.in_proj_b.weight", dense(NUM_V_HEADS, HIDDEN))
            quantized(f"{attn}.in_proj_a.weight", dense(NUM_V_HEADS, HIDDEN))
            preserved(
                f"{attn}.conv1d.weight",
                dense(CONV_DIM * CONV_KERNEL, 1).reshape(CONV_DIM, 1, CONV_KERNEL) * 0.1,
            )
            preserved(f"{attn}.A_log", np.log(rng.uniform(1.0, 16.0, NUM_V_HEADS).astype(np.float32)))
            preserved(f"{attn}.dt_bias", rng.standard_normal(NUM_V_HEADS).astype(np.float32) * 0.1)
            preserved(f"{attn}.norm.weight", ones(VALUE_HEAD_DIM))
            quantized(f"{attn}.out_proj.weight", dense(HIDDEN, VALUE_DIM))
        else:
            attn = f"{root}.self_attn"
            quantized(f"{attn}.q_proj.weight", dense(HEADS * HEAD_DIM * 2, HIDDEN))
            quantized(f"{attn}.k_proj.weight", dense(KV_HEADS * HEAD_DIM, HIDDEN))
            quantized(f"{attn}.v_proj.weight", dense(KV_HEADS * HEAD_DIM, HIDDEN))
            quantized(f"{attn}.o_proj.weight", dense(HIDDEN, HEADS * HEAD_DIM))
            preserved(f"{attn}.q_norm.weight", ones(HEAD_DIM))
            preserved(f"{attn}.k_norm.weight", ones(HEAD_DIM))

    preserved(f"{prefix}.norm.weight", ones(HIDDEN))
    quantized("lm_head.weight", dense(VOCAB, HIDDEN))

    return sorted(entries, key=lambda item: item[0])


def write_shard(path: Path, tensors: list[tuple[str, str, list[int], bytes]]) -> dict:
    """Write one shard with the CF-6 layout and return its header record."""
    ordered: dict[str, dict] = {}
    payloads: list[bytes] = []
    offset = 0
    padding_sequence = 0

    for name, _dtype, _shape, payload in tensors:
        ordered[name] = {
            "dtype": _dtype,
            "shape": _shape,
            "data_offsets": [offset, offset + len(payload)],
        }
        payloads.append(payload)
        offset += len(payload)
        gap = (-offset) % ALIGNMENT
        if gap:
            pad_name = f"{PAD_PREFIX}{padding_sequence:06d}"
            ordered[pad_name] = {
                "dtype": "U8",
                "shape": [gap],
                "data_offsets": [offset, offset + gap],
            }
            payloads.append(b"\x00" * gap)
            offset += gap
            padding_sequence += 1

    encoded = json.dumps(ordered, separators=(",", ":")).encode("utf-8")
    spaces = (-(8 + len(encoded))) % ALIGNMENT
    header_bytes = encoded + bytes([0x20]) * spaces
    data_start = 8 + len(header_bytes)
    assert data_start % ALIGNMENT == 0

    body = bytearray()
    pad_bytes = 0
    for entry, payload in zip(ordered.values(), payloads):
        start, end = entry["data_offsets"]
        assert start == len(body), (start, len(body))
        assert len(payload) == end - start, (len(payload), end - start)
        if entry["dtype"] == "U8":
            pad_bytes += end - start
        body.extend(payload)

    with open(path, "wb") as handle:
        handle.write(struct.pack("<Q", len(header_bytes)))
        handle.write(header_bytes)
        handle.write(body)

    pad_keys = [key for key in ordered if key.startswith(PAD_PREFIX)]
    return {"header": ordered, "pad_keys": pad_keys, "pad_bytes": pad_bytes}


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)

    tensors = build_tensors()
    name = "model-00001-of-00001-q4g64.safetensors"
    record = write_shard(out / name, tensors)

    config = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "tie_word_embeddings": False,
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": HIDDEN,
            "intermediate_size": INTERMEDIATE,
            "num_hidden_layers": LAYERS,
            "num_attention_heads": HEADS,
            "num_key_value_heads": KV_HEADS,
            "head_dim": HEAD_DIM,
            "full_attention_interval": FULL_ATTENTION_INTERVAL,
            "linear_num_key_heads": NUM_K_HEADS,
            "linear_key_head_dim": KEY_HEAD_DIM,
            "linear_num_value_heads": NUM_V_HEADS,
            "linear_value_head_dim": VALUE_HEAD_DIM,
            "linear_conv_kernel_dim": CONV_KERNEL,
            "attention_bias": False,
            "attn_output_gate": True,
            "hidden_act": "silu",
            "rms_norm_eps": RMS_EPS,
            "vocab_size": VOCAB,
            "max_position_embeddings": 2048,
            "tie_word_embeddings": False,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": ROPE_THETA,
                "partial_rotary_factor": PARTIAL_ROTARY,
            },
        },
    }
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    # A byte-level BPE tokenizer is not what this fixture is testing, so the
    # engine reads the real one when a path is supplied and this fallback
    # otherwise: one token per UTF-8 byte plus a small set of named tokens.
    vocab = {chr(i): i for i in range(256)}
    for offset, special in enumerate(["<pad>", "<unk>", "<s>", "</s>"]):
        vocab[special] = 256 + offset
    tokenizer = {
        "version": "1.0",
        "added_tokens": [],
        "normalizer": None,
        "pre_tokenizer": None,
        "post_processor": None,
        "decoder": None,
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
    }
    (out / "tokenizer.json").write_text(json.dumps(tokenizer) + "\n")

    real = {k: v for k, v in record["header"].items() if not k.startswith(PAD_PREFIX)}
    index = {
        "metadata": {
            "total_size": sum(
                (v["data_offsets"][1] - v["data_offsets"][0]) for v in real.values()
            ),
            "quantization": {"mode": "affine", "bits": BITS, "group_size": GROUP_SIZE},
            "converter": {"name": "make_fixture", "version": "0.0.0"},
            "manifest_sha256": "fixture",
            "alignment": ALIGNMENT,
            "alignment_pad_prefix": PAD_PREFIX,
            "alignment_pad_bytes": {name: record["pad_bytes"]},
            "alignment_pad_bytes_total": record["pad_bytes"],
            "excluded_keys": [],
            "source_shards": {name: {"source": "fixture", "source_sha256": "fixture"}},
        },
        "weight_map": {key: name for key in real},
        "padding_map": {name: list(record["pad_keys"])},
    }
    (out / "index.json").write_text(json.dumps(index, indent=2) + "\n")

    print(f"wrote {out / name}")
    print(f"tensors {len(real)}, padding {len(record['pad_keys'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
