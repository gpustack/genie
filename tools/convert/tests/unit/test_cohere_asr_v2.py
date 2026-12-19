"""Unit tests for the `cohere_asr_v2` adapter, manifest, drive, validate, and upload."""

from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path

from convert.convert.classify import classify_keys
from convert.convert.drive import DriveError, _discover_num_hidden_layers, convert_model
from convert.convert.layout import ALIGNMENT, WEIGHT_ALIGNMENT
from convert.convert.manifest import load as load_manifest
from convert.convert.manifest import resolve_precision_plan, validate_against_keys
from convert.convert.models.cohere_asr_v2 import (
    COHERE_ASR_V2_MANIFEST_PATH,
    COHERE_ASR_V2_REQUIRED_RUNTIME_FILES,
    ConfigError,
    build_dynamic_preset_rules,
    check_emitted_tensors,
    validate_cohere_asr_v2_config,
)
from convert.convert.quantize import f32_to_bf16_u16
from convert.convert.reader import read_header
from convert.convert.upload import render_model_card
from convert.convert.validate import validate_output


def _bf16_payload(count: int, seed: int = 0) -> bytes:
    """Return deterministic non-degenerate BF16 payload bytes."""
    vals = [
        f32_to_bf16_u16((((i + seed) % 257) - 128) * 0.015625)
        for i in range(count)
    ]
    return struct.pack(f"<{count}H", *vals)


def _write_safetensors(
    path: Path,
    tensors: list[tuple[str, str, tuple[int, ...], bytes]],
    *,
    header_pad: int = 0,
) -> None:
    """Write a raw safetensors file with optional trailing header spaces."""
    header: dict[str, dict] = {}
    body = bytearray()
    offset = 0
    for name, dtype, shape, payload in tensors:
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(payload)],
        }
        offset += len(payload)
        body.extend(payload)
    raw_header = json.dumps(header, separators=(",", ":")).encode("utf-8") + (
        b" " * header_pad
    )
    path.write_bytes(struct.pack("<Q", len(raw_header)) + raw_header + bytes(body))


def _make_config(
    *,
    enc_layers: int = 2,
    enc_hidden: int = 64,
    enc_heads: int = 4,
    enc_inter: int = 128,
    dec_layers: int = 1,
    dec_hidden: int = 64,
    dec_heads: int = 4,
    dec_kv_heads: int = 2,
    dec_head_dim: int = 16,
    dec_inter: int = 128,
    vocab_size: int = 128,
    word_timestamp_layer: int = 0,
    word_boundary_layer: int = 1,
) -> dict:
    return {
        "architectures": ["CohereAsrV2ForConditionalGeneration"],
        "model_type": "cohere_asr_v2",
        "dtype": "bfloat16",
        "is_encoder_decoder": True,
        "tie_word_embeddings": True,
        "vocab_size": vocab_size,
        "pad_token_id": 2,
        "bos_token_id": 4,
        "eos_token_id": 3,
        "decoder_start_token_id": 13764,
        "encoder_config": {
            "model_type": "cohere_asr_v2_encoder",
            "hidden_size": enc_hidden,
            "num_hidden_layers": enc_layers,
            "num_attention_heads": enc_heads,
            "intermediate_size": enc_inter,
            "hidden_act": "silu",
            "attention_bias": False,
            "mlp_bias": True,
            "rms_norm_eps": 2.44140625e-10,
            "convolution_bias": True,
            "conv_kernel_size": 9,
            "subsampling_factor": 8,
            "subsampling_conv_channels": 16,
            "subsampling_conv_kernel_size": 3,
            "subsampling_conv_stride": 2,
            "num_mel_bins": 16,
            "attention_output_bias": True,
            "feed_forward_residual_scale": 0.5,
            "qk_norm": True,
            "subsampling_act": "silu",
        },
        "decoder_config": {
            "model_type": "cohere_asr_v2_decoder",
            "vocab_size": vocab_size,
            "hidden_size": dec_hidden,
            "num_hidden_layers": dec_layers,
            "num_attention_heads": dec_heads,
            "num_key_value_heads": dec_kv_heads,
            "head_dim": dec_head_dim,
            "intermediate_size": dec_inter,
            "hidden_act": "silu",
            "rms_norm_eps": 2.44140625e-10,
            "attention_bias": False,
            "mlp_bias": False,
            "max_position_embeddings": 512,
            "pad_token_id": 2,
            "bos_token_id": 4,
            "eos_token_id": 3,
            "encoder_hidden_size": enc_hidden,
        },
        "alignment_head_config": {
            "model_type": "cohere_asr_v2_alignment_head",
            "word_timestamp_layer": word_timestamp_layer,
            "vocab_size": 64,
            "word_boundary_layer": word_boundary_layer,
            "hidden_size": 16,
            "kernel_size": 5,
            "word_boundary_dilations": [1, 2, 4, 8],
        },
    }


def _inventory_keys(enc_layers: int, dec_layers: int) -> list[str]:
    """Generate the exact upstream Cohere Transcribe 2.0 tensor key inventory."""
    keys = [
        "preprocessor.featurizer.fb",
        "preprocessor.featurizer.window",
        "encoder.pre_encode.conv.0.weight",
        "encoder.pre_encode.conv.0.bias",
        "encoder.pre_encode.conv.2.weight",
        "encoder.pre_encode.conv.2.bias",
        "encoder.pre_encode.conv.3.weight",
        "encoder.pre_encode.conv.3.bias",
        "encoder.pre_encode.out.weight",
        "encoder.pre_encode.out.bias",
        "encoder.final_norm.weight",
        "aux_ctc.heads.8.net.1.weight",
        "aux_ctc.heads.8.net.1.bias",
        "aux_ctc.boundary_head.enc_proj.weight",
        "aux_ctc.boundary_head.enc_proj.bias",
        "aux_ctc.boundary_head.mel_proj.weight",
        "aux_ctc.boundary_head.mel_proj.bias",
        "aux_ctc.boundary_head.out.weight",
        "aux_ctc.boundary_head.out.bias",
        "aux_ctc.boundary_head.sub",
        "transf_decoder._decoder.embedding.token_embedding.weight",
        "transf_decoder._decoder.encoder_bridge.weight",
        "transf_decoder._decoder.final_norm.weight",
    ]
    for b in range(4):
        keys.extend(
            [
                f"aux_ctc.boundary_head.blocks.{b}.conv.weight",
                f"aux_ctc.boundary_head.blocks.{b}.conv.bias",
                f"aux_ctc.boundary_head.blocks.{b}.norm.weight",
                f"aux_ctc.boundary_head.blocks.{b}.norm.bias",
                f"aux_ctc.boundary_head.blocks.{b}.pw.weight",
                f"aux_ctc.boundary_head.blocks.{b}.pw.bias",
            ]
        )
    for i in range(enc_layers):
        p = f"encoder.layers.{i}"
        keys.extend(
            [
                f"{p}.norm_self_att.weight",
                f"{p}.self_attn.q_norm.weight",
                f"{p}.self_attn.k_norm.weight",
                f"{p}.self_attn.linear_q.weight",
                f"{p}.self_attn.linear_k.weight",
                f"{p}.self_attn.linear_v.weight",
                f"{p}.self_attn.linear_out.weight",
                f"{p}.self_attn.linear_out.bias",
                f"{p}.norm_feed_forward1.weight",
                f"{p}.feed_forward1.gate_proj.weight",
                f"{p}.feed_forward1.gate_proj.bias",
                f"{p}.feed_forward1.up_proj.weight",
                f"{p}.feed_forward1.up_proj.bias",
                f"{p}.feed_forward1.down_proj.weight",
                f"{p}.feed_forward1.down_proj.bias",
                f"{p}.norm_feed_forward2.weight",
                f"{p}.feed_forward2.gate_proj.weight",
                f"{p}.feed_forward2.gate_proj.bias",
                f"{p}.feed_forward2.up_proj.weight",
                f"{p}.feed_forward2.up_proj.bias",
                f"{p}.feed_forward2.down_proj.weight",
                f"{p}.feed_forward2.down_proj.bias",
                f"{p}.norm_conv.weight",
                f"{p}.conv.pointwise_conv1.weight",
                f"{p}.conv.pointwise_conv1.bias",
                f"{p}.conv.depthwise_conv.weight",
                f"{p}.conv.depthwise_conv.bias",
                f"{p}.conv.batch_norm.weight",
                f"{p}.conv.batch_norm.bias",
                f"{p}.conv.batch_norm.running_mean",
                f"{p}.conv.batch_norm.running_var",
                f"{p}.conv.batch_norm.num_batches_tracked",
                f"{p}.conv.pointwise_conv2.weight",
                f"{p}.conv.pointwise_conv2.bias",
            ]
        )
    for i in range(dec_layers):
        p = f"transf_decoder._decoder.layers.{i}"
        keys.extend(
            [
                f"{p}.self_norm.weight",
                f"{p}.self_attention.q_norm.weight",
                f"{p}.self_attention.k_norm.weight",
                f"{p}.self_attention.q_proj.weight",
                f"{p}.self_attention.k_proj.weight",
                f"{p}.self_attention.v_proj.weight",
                f"{p}.self_attention.o_proj.weight",
                f"{p}.cross_norm.weight",
                f"{p}.cross_attention.q_norm.weight",
                f"{p}.cross_attention.k_norm.weight",
                f"{p}.cross_attention.q_proj.weight",
                f"{p}.cross_attention.k_proj.weight",
                f"{p}.cross_attention.v_proj.weight",
                f"{p}.cross_attention.o_proj.weight",
                f"{p}.ffn_norm.weight",
                f"{p}.ffn.gate_proj.weight",
                f"{p}.ffn.up_proj.weight",
                f"{p}.ffn.down_proj.weight",
            ]
        )
    return keys


def _build_mini_cohere_checkpoint(
    src_dir: Path,
    *,
    enc_layers: int = 2,
    enc_hidden: int = 64,
    enc_inter: int = 128,
    dec_layers: int = 1,
    dec_hidden: int = 64,
    dec_inter: int = 128,
    unaligned_data_base_mod_16: int | None = 8,
    include_fp8_scales: bool = True,
) -> dict:
    """Create a complete synthetic single-shard `cohere_asr_v2` source checkpoint."""
    src_dir.mkdir(parents=True, exist_ok=True)
    cfg = _make_config(
        enc_layers=enc_layers,
        enc_hidden=enc_hidden,
        enc_heads=4,
        enc_inter=enc_inter,
        dec_layers=dec_layers,
        dec_hidden=dec_hidden,
        dec_heads=4,
        dec_kv_heads=2,
        dec_head_dim=dec_hidden // 4,
        dec_inter=dec_inter,
        word_timestamp_layer=0,
        word_boundary_layer=max(0, enc_layers - 1),
    )
    (src_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    for rel in COHERE_ASR_V2_REQUIRED_RUNTIME_FILES:
        if rel == "config.json":
            continue
        dst = src_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if rel.endswith(".json"):
            dst.write_text(json.dumps({"file": rel}), encoding="utf-8")
        else:
            dst.write_text("{{ text }}", encoding="utf-8")

    tensors: list[tuple[str, str, tuple[int, ...], bytes]] = [
        ("preprocessor.featurizer.fb", "BF16", (1, 16, 17), _bf16_payload(16 * 17, 1)),
        ("preprocessor.featurizer.window", "BF16", (16,), _bf16_payload(16, 2)),
        ("encoder.pre_encode.conv.0.weight", "BF16", (16, 1, 3, 3), _bf16_payload(16 * 9, 3)),
        ("encoder.pre_encode.conv.0.bias", "BF16", (16,), _bf16_payload(16, 4)),
        ("encoder.pre_encode.out.weight", "BF16", (enc_hidden, 64), _bf16_payload(enc_hidden * 64, 5)),
        ("encoder.pre_encode.out.bias", "BF16", (enc_hidden,), _bf16_payload(enc_hidden, 6)),
        ("encoder.final_norm.weight", "BF16", (enc_hidden,), _bf16_payload(enc_hidden, 7)),
        ("aux_ctc.heads.8.net.1.weight", "BF16", (64, enc_hidden, 1), _bf16_payload(64 * enc_hidden, 8)),
        ("aux_ctc.heads.8.net.1.bias", "BF16", (64,), _bf16_payload(64, 9)),
        ("aux_ctc.boundary_head.enc_proj.weight", "BF16", (16, enc_hidden), _bf16_payload(16 * enc_hidden, 10)),
        ("aux_ctc.boundary_head.enc_proj.bias", "BF16", (16,), _bf16_payload(16, 11)),
        ("aux_ctc.boundary_head.mel_proj.weight", "BF16", (16, 16, 5), _bf16_payload(16 * 16 * 5, 12)),
        ("aux_ctc.boundary_head.mel_proj.bias", "BF16", (16,), _bf16_payload(16, 13)),
        ("aux_ctc.boundary_head.blocks.0.conv.weight", "BF16", (16, 16, 5), _bf16_payload(16 * 16 * 5, 14)),
        ("aux_ctc.boundary_head.blocks.0.conv.bias", "BF16", (16,), _bf16_payload(16, 15)),
        ("aux_ctc.boundary_head.blocks.0.norm.weight", "BF16", (16,), _bf16_payload(16, 16)),
        ("aux_ctc.boundary_head.blocks.0.norm.bias", "BF16", (16,), _bf16_payload(16, 17)),
        ("aux_ctc.boundary_head.blocks.0.pw.weight", "BF16", (16, 16, 1), _bf16_payload(16 * 16, 18)),
        ("aux_ctc.boundary_head.blocks.0.pw.bias", "BF16", (16,), _bf16_payload(16, 19)),
        ("aux_ctc.boundary_head.out.weight", "BF16", (2, 16, 1), _bf16_payload(32, 20)),
        ("aux_ctc.boundary_head.out.bias", "BF16", (2,), _bf16_payload(2, 21)),
        ("aux_ctc.boundary_head.sub", "BF16", (8, 16), _bf16_payload(128, 22)),
        ("transf_decoder._decoder.embedding.token_embedding.weight", "BF16", (128, dec_hidden), _bf16_payload(128 * dec_hidden, 23)),
        ("transf_decoder._decoder.encoder_bridge.weight", "BF16", (dec_hidden, enc_hidden), _bf16_payload(dec_hidden * enc_hidden, 24)),
        ("transf_decoder._decoder.final_norm.weight", "BF16", (dec_hidden,), _bf16_payload(dec_hidden, 25)),
    ]

    for i in range(enc_layers):
        p = f"encoder.layers.{i}"
        s = 100 + i * 30
        tensors.extend(
            [
                (f"{p}.norm_self_att.weight", "BF16", (enc_hidden,), _bf16_payload(enc_hidden, s)),
                (f"{p}.self_attn.q_norm.weight", "BF16", (enc_hidden // 4,), _bf16_payload(enc_hidden // 4, s + 1)),
                (f"{p}.self_attn.k_norm.weight", "BF16", (enc_hidden // 4,), _bf16_payload(enc_hidden // 4, s + 2)),
                (f"{p}.self_attn.linear_q.weight", "BF16", (enc_hidden, enc_hidden), _bf16_payload(enc_hidden * enc_hidden, s + 3)),
                (f"{p}.self_attn.linear_k.weight", "BF16", (enc_hidden, enc_hidden), _bf16_payload(enc_hidden * enc_hidden, s + 4)),
                (f"{p}.self_attn.linear_v.weight", "BF16", (enc_hidden, enc_hidden), _bf16_payload(enc_hidden * enc_hidden, s + 5)),
                (f"{p}.self_attn.linear_out.weight", "BF16", (enc_hidden, enc_hidden), _bf16_payload(enc_hidden * enc_hidden, s + 6)),
                (f"{p}.self_attn.linear_out.bias", "BF16", (enc_hidden,), _bf16_payload(enc_hidden, s + 7)),
                (f"{p}.norm_feed_forward1.weight", "BF16", (enc_hidden,), _bf16_payload(enc_hidden, s + 8)),
                (f"{p}.feed_forward1.gate_proj.weight", "BF16", (enc_inter, enc_hidden), _bf16_payload(enc_inter * enc_hidden, s + 9)),
                (f"{p}.feed_forward1.gate_proj.bias", "BF16", (enc_inter,), _bf16_payload(enc_inter, s + 10)),
                (f"{p}.feed_forward1.up_proj.weight", "BF16", (enc_inter, enc_hidden), _bf16_payload(enc_inter * enc_hidden, s + 11)),
                (f"{p}.feed_forward1.up_proj.bias", "BF16", (enc_inter,), _bf16_payload(enc_inter, s + 12)),
                (f"{p}.feed_forward1.down_proj.weight", "BF16", (enc_hidden, enc_inter), _bf16_payload(enc_hidden * enc_inter, s + 13)),
                (f"{p}.feed_forward1.down_proj.bias", "BF16", (enc_hidden,), _bf16_payload(enc_hidden, s + 14)),
                (f"{p}.norm_feed_forward2.weight", "BF16", (enc_hidden,), _bf16_payload(enc_hidden, s + 15)),
                (f"{p}.feed_forward2.gate_proj.weight", "BF16", (enc_inter, enc_hidden), _bf16_payload(enc_inter * enc_hidden, s + 16)),
                (f"{p}.feed_forward2.gate_proj.bias", "BF16", (enc_inter,), _bf16_payload(enc_inter, s + 17)),
                (f"{p}.feed_forward2.up_proj.weight", "BF16", (enc_inter, enc_hidden), _bf16_payload(enc_inter * enc_hidden, s + 18)),
                (f"{p}.feed_forward2.up_proj.bias", "BF16", (enc_inter,), _bf16_payload(enc_inter, s + 19)),
                (f"{p}.feed_forward2.down_proj.weight", "BF16", (enc_hidden, enc_inter), _bf16_payload(enc_hidden * enc_inter, s + 20)),
                (f"{p}.feed_forward2.down_proj.bias", "BF16", (enc_hidden,), _bf16_payload(enc_hidden, s + 21)),
                (f"{p}.norm_conv.weight", "BF16", (enc_hidden,), _bf16_payload(enc_hidden, s + 22)),
                # 3D [out, in, 1] pointwise conv weights paired with 1D additive .bias!
                (f"{p}.conv.pointwise_conv1.weight", "BF16", (enc_hidden * 2, enc_hidden, 1), _bf16_payload(enc_hidden * 2 * enc_hidden, s + 23)),
                (f"{p}.conv.pointwise_conv1.bias", "BF16", (enc_hidden * 2,), _bf16_payload(enc_hidden * 2, s + 24)),
                (f"{p}.conv.depthwise_conv.weight", "BF16", (enc_hidden, 1, 9), _bf16_payload(enc_hidden * 9, s + 25)),
                (f"{p}.conv.depthwise_conv.bias", "BF16", (enc_hidden,), _bf16_payload(enc_hidden, s + 26)),
                (f"{p}.conv.batch_norm.weight", "BF16", (enc_hidden,), _bf16_payload(enc_hidden, s + 27)),
                (f"{p}.conv.batch_norm.bias", "BF16", (enc_hidden,), _bf16_payload(enc_hidden, s + 28)),
                (f"{p}.conv.batch_norm.running_mean", "BF16", (enc_hidden,), _bf16_payload(enc_hidden, s + 29)),
                (f"{p}.conv.batch_norm.running_var", "BF16", (enc_hidden,), _bf16_payload(enc_hidden, s + 30)),
                (f"{p}.conv.batch_norm.num_batches_tracked", "I64", (), struct.pack("<q", 42)),
                (f"{p}.conv.pointwise_conv2.weight", "BF16", (enc_hidden, enc_hidden, 1), _bf16_payload(enc_hidden * enc_hidden, s + 31)),
                (f"{p}.conv.pointwise_conv2.bias", "BF16", (enc_hidden,), _bf16_payload(enc_hidden, s + 32)),
            ]
        )

    kv_out = dec_hidden // 2
    for i in range(dec_layers):
        p = f"transf_decoder._decoder.layers.{i}"
        s = 400 + i * 20
        tensors.extend(
            [
                (f"{p}.self_norm.weight", "BF16", (dec_hidden,), _bf16_payload(dec_hidden, s)),
                (f"{p}.self_attention.q_norm.weight", "BF16", (dec_hidden // 4,), _bf16_payload(dec_hidden // 4, s + 1)),
                (f"{p}.self_attention.k_norm.weight", "BF16", (dec_hidden // 4,), _bf16_payload(dec_hidden // 4, s + 2)),
                (f"{p}.self_attention.q_proj.weight", "BF16", (dec_hidden, dec_hidden), _bf16_payload(dec_hidden * dec_hidden, s + 3)),
                (f"{p}.self_attention.k_proj.weight", "BF16", (kv_out, dec_hidden), _bf16_payload(kv_out * dec_hidden, s + 4)),
                (f"{p}.self_attention.v_proj.weight", "BF16", (kv_out, dec_hidden), _bf16_payload(kv_out * dec_hidden, s + 5)),
                (f"{p}.self_attention.o_proj.weight", "BF16", (dec_hidden, dec_hidden), _bf16_payload(dec_hidden * dec_hidden, s + 6)),
                (f"{p}.cross_norm.weight", "BF16", (dec_hidden,), _bf16_payload(dec_hidden, s + 7)),
                (f"{p}.cross_attention.q_norm.weight", "BF16", (dec_hidden // 4,), _bf16_payload(dec_hidden // 4, s + 8)),
                (f"{p}.cross_attention.k_norm.weight", "BF16", (dec_hidden // 4,), _bf16_payload(dec_hidden // 4, s + 9)),
                (f"{p}.cross_attention.q_proj.weight", "BF16", (dec_hidden, dec_hidden), _bf16_payload(dec_hidden * dec_hidden, s + 10)),
                (f"{p}.cross_attention.k_proj.weight", "BF16", (dec_hidden, dec_hidden), _bf16_payload(dec_hidden * dec_hidden, s + 11)),
                (f"{p}.cross_attention.v_proj.weight", "BF16", (dec_hidden, dec_hidden), _bf16_payload(dec_hidden * dec_hidden, s + 12)),
                (f"{p}.cross_attention.o_proj.weight", "BF16", (dec_hidden, dec_hidden), _bf16_payload(dec_hidden * dec_hidden, s + 13)),
                (f"{p}.ffn_norm.weight", "BF16", (dec_hidden,), _bf16_payload(dec_hidden, s + 14)),
                (f"{p}.ffn.gate_proj.weight", "BF16", (dec_inter, dec_hidden), _bf16_payload(dec_inter * dec_hidden, s + 15)),
                (f"{p}.ffn.up_proj.weight", "BF16", (dec_inter, dec_hidden), _bf16_payload(dec_inter * dec_hidden, s + 16)),
                (f"{p}.ffn.down_proj.weight", "BF16", (dec_hidden, dec_inter), _bf16_payload(dec_hidden * dec_inter, s + 17)),
            ]
        )

    header_pad = 0
    if unaligned_data_base_mod_16 is not None:
        raw_len = len(
            json.dumps(
                {
                    name: {
                        "dtype": dtype,
                        "shape": list(shape),
                        "data_offsets": [0, len(payload)],
                    }
                    for name, dtype, shape, payload in tensors
                },
                separators=(",", ":"),
            ).encode("utf-8")
        )
        # Measure exact unpadded header length using real offsets.
        hdr_tmp: dict[str, dict] = {}
        off = 0
        for name, dtype, shape, payload in tensors:
            hdr_tmp[name] = {
                "dtype": dtype,
                "shape": list(shape),
                "data_offsets": [off, off + len(payload)],
            }
            off += len(payload)
        raw_len = len(json.dumps(hdr_tmp, separators=(",", ":")).encode("utf-8"))
        header_pad = (unaligned_data_base_mod_16 - (8 + raw_len)) % 16

    _write_safetensors(src_dir / "model.safetensors", tensors, header_pad=header_pad)
    if include_fp8_scales:
        # Sibling auxiliary file with foreign tensors must be ignored completely.
        _write_safetensors(
            src_dir / "fp8_scales.safetensors",
            [("foreign.fp8.scale", "F32", (1,), struct.pack("<f", 1.0))],
        )
    return cfg


class CohereAsrV2ConfigAndManifestTest(unittest.TestCase):
    def test_valid_nano_and_2b_configs(self):
        validate_cohere_asr_v2_config(
            _make_config(enc_layers=24, enc_hidden=768, enc_heads=8, enc_inter=2304, dec_layers=4, dec_hidden=1024, dec_heads=8, dec_kv_heads=4, dec_head_dim=128, dec_inter=3072, vocab_size=16384, word_timestamp_layer=8, word_boundary_layer=18)
        )
        validate_cohere_asr_v2_config(
            _make_config(enc_layers=48, enc_hidden=1280, enc_heads=8, enc_inter=3840, dec_layers=8, dec_hidden=1024, dec_heads=8, dec_kv_heads=4, dec_head_dim=128, dec_inter=3072, vocab_size=16384, word_timestamp_layer=8, word_boundary_layer=24)
        )

    def test_config_validation_rejects_bad_configs(self):
        bad_arch = _make_config()
        bad_arch["architectures"] = ["OtherModel"]
        with self.assertRaises(ConfigError):
            validate_cohere_asr_v2_config(bad_arch)

        bad_mt = _make_config()
        bad_mt["model_type"] = "qwen3_5"
        with self.assertRaises(ConfigError):
            validate_cohere_asr_v2_config(bad_mt)

        missing_enc = _make_config()
        del missing_enc["encoder_config"]
        with self.assertRaises(ConfigError):
            validate_cohere_asr_v2_config(missing_enc)

        mismatch_bridge = _make_config()
        mismatch_bridge["decoder_config"]["encoder_hidden_size"] = 999
        with self.assertRaises(ConfigError):
            validate_cohere_asr_v2_config(mismatch_bridge)

        bad_align_layer = _make_config(enc_layers=2, word_boundary_layer=2)
        with self.assertRaises(ConfigError):
            validate_cohere_asr_v2_config(bad_align_layer)

    def test_nested_layer_discovery(self):
        nano = _make_config(enc_layers=24, dec_layers=4)
        self.assertEqual(_discover_num_hidden_layers(nano), 28)
        full = _make_config(enc_layers=48, dec_layers=8)
        self.assertEqual(_discover_num_hidden_layers(full), 56)
        self.assertEqual(_discover_num_hidden_layers({"num_hidden_layers": 12}), 12)
        with self.assertRaises(DriveError):
            _discover_num_hidden_layers({"model_type": "cohere_asr_v2"})

    def test_manifest_classifies_full_nano_and_2b_key_inventories(self):
        manifest = load_manifest(COHERE_ASR_V2_MANIFEST_PATH)
        for enc_l, dec_l, expected_quant in ((24, 4, 332), (48, 8, 664)):
            with self.subTest(enc_layers=enc_l, dec_layers=dec_l):
                keys = _inventory_keys(enc_l, dec_l)
                validate_against_keys(manifest, keys)
                classified = classify_keys(keys, manifest)
                self.assertEqual(len(classified.quantized), expected_quant)
                self.assertEqual(len(classified.excluded), 0)
                self.assertIn(
                    "encoder.layers.0.conv.pointwise_conv1.weight",
                    classified.quantized,
                )
                self.assertIn(
                    "encoder.layers.0.conv.pointwise_conv1.bias",
                    classified.preserved,
                )
                self.assertIn(
                    "encoder.layers.0.conv.depthwise_conv.weight",
                    classified.preserved,
                )
                self.assertIn(
                    "encoder.layers.0.conv.batch_norm.num_batches_tracked",
                    classified.preserved,
                )
                self.assertIn(
                    "transf_decoder._decoder.embedding.token_embedding.weight",
                    classified.preserved,
                )
                self.assertIn(
                    "transf_decoder._decoder.encoder_bridge.weight",
                    classified.preserved,
                )


class CohereAsrV2ConvertValidateAndCardTest(unittest.TestCase):
    def test_q4_dynamic_converts_validates_and_ignores_fp8_scales(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            out = Path(tmp) / "out"
            _build_mini_cohere_checkpoint(
                src, unaligned_data_base_mod_16=8, include_fp8_scales=True
            )

            # Confirm source actually mimics Nano's unaligned data_base % 16 == 8.
            self.assertEqual(read_header(src / "model.safetensors").data_start % 16, 8)

            summary = convert_model(
                src,
                out,
                preset="q4-dynamic",
                source_repo="CohereLabs/cohere-transcribe-2.0-nano",
                quantize_backend="stdlib",
            )
            self.assertEqual(summary["quantization"]["bits"], 4)
            self.assertEqual(summary["quantization"]["group_size"], 64)

            findings = validate_output(out)
            self.assertEqual(findings, (), f"unexpected findings: {findings}")

            # Verify nested alignment_tokenizer files were copied verbatim.
            for rel in COHERE_ASR_V2_REQUIRED_RUNTIME_FILES:
                self.assertTrue((out / rel).is_file(), f"missing runtime file: {rel}")

            shard_path = out / summary["shards"][0]["output"]
            hdr = read_header(shard_path)
            self.assertEqual(hdr.data_start % ALIGNMENT, 0)
            by_name = {entry.name: entry for entry in hdr.entries}

            # Sibling fp8_scales.safetensors must be completely absent.
            self.assertNotIn("foreign.fp8.scale", by_name)

            # 3D [out, in, 1] pointwise conv squeezed to 2D Q6G64 with coexisting 1D .bias and 2D .biases!
            pw_w = by_name["encoder.layers.0.conv.pointwise_conv1.weight"]
            pw_s = by_name["encoder.layers.0.conv.pointwise_conv1.scales"]
            pw_qb = by_name["encoder.layers.0.conv.pointwise_conv1.biases"]
            pw_b = by_name["encoder.layers.0.conv.pointwise_conv1.bias"]
            self.assertEqual(pw_w.dtype, "U32")
            self.assertEqual(pw_w.shape, (128, 12))  # 64 * 6 // 32 = 12
            self.assertEqual(pw_s.dtype, "BF16")
            self.assertEqual(pw_s.shape, (128, 1))
            self.assertEqual(pw_qb.dtype, "BF16")
            self.assertEqual(pw_qb.shape, (128, 1))
            self.assertEqual(pw_b.dtype, "BF16")
            self.assertEqual(pw_b.shape, (128,))

            # Compact encoder (`enc_hidden=64 <= 1024`, 2L, `word_timestamp_layer=0`):
            # Candidate D promotes CTC stem layer 0 to 5-bit (`64*5//32 = 10`) and final
            # layer 1 to 6-bit (`64*6//32 = 12`); encoder attn at 6-bit, decoder at 8-bit.
            self.assertEqual(
                by_name["encoder.layers.0.feed_forward1.gate_proj.weight"].shape,
                (128, 10),  # 64 * 5 // 32 = 10
            )
            self.assertEqual(
                by_name["encoder.layers.1.feed_forward1.gate_proj.weight"].shape,
                (128, 12),  # 64 * 6 // 32 = 12
            )
            self.assertEqual(
                by_name["encoder.layers.0.self_attn.linear_q.weight"].shape,
                (64, 12),  # 64 * 6 // 32 = 12
            )
            self.assertEqual(
                by_name["transf_decoder._decoder.layers.0.ffn.gate_proj.weight"].shape,
                (128, 16),  # 64 * 8 // 32 = 16
            )

            # Preserved tensors remain BF16 (or I64 counter).
            self.assertEqual(by_name["preprocessor.featurizer.fb"].dtype, "BF16")
            self.assertEqual(by_name["encoder.pre_encode.out.weight"].dtype, "BF16")
            self.assertEqual(by_name["encoder.layers.0.conv.depthwise_conv.weight"].dtype, "BF16")
            self.assertEqual(by_name["encoder.layers.0.conv.batch_norm.num_batches_tracked"].dtype, "I64")
            self.assertEqual(by_name["aux_ctc.heads.8.net.1.weight"].dtype, "BF16")
            self.assertEqual(by_name["transf_decoder._decoder.embedding.token_embedding.weight"].dtype, "BF16")
            self.assertEqual(by_name["transf_decoder._decoder.encoder_bridge.weight"].dtype, "BF16")

            # Every GPU weight tensor starts on a 16B absolute offset.
            for entry in hdr.entries:
                if len(entry.shape) >= 2 and (
                    entry.dtype == "U32" or entry.nbytes % WEIGHT_ALIGNMENT == 0
                ):
                    self.assertEqual(
                        (hdr.data_start + entry.relative_start) % WEIGHT_ALIGNMENT,
                        0,
                        f"unaligned tensor: {entry.name}",
                    )

            # Generated model card exists and follows ASR metadata contract.
            card = (out / "README.md").read_text(encoding="utf-8")
            self.assertIn("pipeline_tag: automatic-speech-recognition", card)
            self.assertIn("license: apache-2.0", card)
            self.assertIn("base_model_relation: quantized", card)
            self.assertIn("genie transcribe", card)
            self.assertNotIn("genie generate", card)
            self.assertNotIn("/var/", card)
            self.assertNotIn("/tmp/", card)
            self.assertNotIn("/Users/", card)

    def test_q5_and_q8_dynamic_presets(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            _build_mini_cohere_checkpoint(src, include_fp8_scales=False)

            out_q5 = Path(tmp) / "out_q5"
            s5 = convert_model(src, out_q5, preset="q5-dynamic", quantize_backend="stdlib")
            self.assertEqual(validate_output(out_q5), ())
            h5 = {e.name: e for e in read_header(out_q5 / s5["shards"][0]["output"]).entries}
            self.assertEqual(h5["encoder.layers.0.feed_forward1.gate_proj.weight"].shape, (128, 10))
            self.assertEqual(h5["encoder.layers.0.conv.pointwise_conv1.weight"].shape, (128, 16))
            self.assertEqual(h5["transf_decoder._decoder.layers.0.ffn.gate_proj.weight"].shape, (128, 16))

            out_q8 = Path(tmp) / "out_q8"
            s8 = convert_model(src, out_q8, preset="q8-dynamic", quantize_backend="stdlib")
            self.assertEqual(validate_output(out_q8), ())
            h8 = {e.name: e for e in read_header(out_q8 / s8["shards"][0]["output"]).entries}
            self.assertEqual(h8["encoder.layers.0.feed_forward1.gate_proj.weight"].shape, (128, 16))
            self.assertEqual(h8["encoder.layers.0.conv.pointwise_conv1.weight"].shape, (128, 16))
            self.assertEqual(h8["transf_decoder._decoder.embedding.token_embedding.weight"].dtype, "BF16")

    def test_preserve_sensitive_tiers_and_non_expert_refusal(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            _build_mini_cohere_checkpoint(src, include_fp8_scales=False)

            out_gates = Path(tmp) / "out_gates"
            sg = convert_model(
                src,
                out_gates,
                preset="q4-dynamic",
                preserve_sensitive="gates",
                quantize_backend="stdlib",
            )
            self.assertEqual(validate_output(out_gates), ())
            hg = {e.name: e for e in read_header(out_gates / sg["shards"][0]["output"]).entries}
            self.assertEqual(hg["encoder.layers.0.conv.pointwise_conv1.weight"].dtype, "BF16")
            self.assertEqual(hg["encoder.layers.0.conv.pointwise_conv1.weight"].shape, (128, 64))
            self.assertEqual(hg["encoder.layers.0.conv.pointwise_conv1.bias"].dtype, "BF16")
            self.assertEqual(hg["transf_decoder._decoder.layers.0.ffn.gate_proj.weight"].dtype, "U32")

            out_sens = Path(tmp) / "out_sens"
            ss = convert_model(
                src,
                out_sens,
                preset="q4-dynamic",
                preserve_sensitive="sensitive",
                quantize_backend="stdlib",
            )
            self.assertEqual(validate_output(out_sens), ())
            hs = {e.name: e for e in read_header(out_sens / ss["shards"][0]["output"]).entries}
            self.assertEqual(hs["encoder.layers.0.conv.pointwise_conv1.weight"].dtype, "BF16")
            self.assertEqual(hs["transf_decoder._decoder.layers.0.ffn.gate_proj.weight"].dtype, "BF16")
            self.assertEqual(hs["encoder.layers.0.self_attn.linear_q.weight"].dtype, "U32")
            # CTC-stem FFN (layer 0 <= word_timestamp_layer) promoted to 6-bit (64 * 6 // 32 = 12).
            self.assertEqual(hs["encoder.layers.0.feed_forward1.gate_proj.weight"].shape, (128, 12))

            out_trunk = Path(tmp) / "out_trunk"
            st = convert_model(
                src,
                out_trunk,
                preset="q4-dynamic",
                preserve_sensitive="trunk",
                quantize_backend="stdlib",
            )
            self.assertEqual(validate_output(out_trunk), ())
            ht = {e.name: e for e in read_header(out_trunk / st["shards"][0]["output"]).entries}
            self.assertEqual(ht["encoder.layers.0.self_attn.linear_q.weight"].dtype, "BF16")
            self.assertEqual(ht["encoder.layers.0.feed_forward1.gate_proj.weight"].dtype, "U32")
            # CTC-stem FFN promoted to 8-bit under trunk tier (64 * 8 // 32 = 16).
            self.assertEqual(ht["encoder.layers.0.feed_forward1.gate_proj.weight"].shape, (128, 16))

            with self.assertRaises(DriveError):
                convert_model(
                    src,
                    Path(tmp) / "out_refused",
                    preset="q4-dynamic",
                    preserve_sensitive="non-expert",
                    quantize_backend="stdlib",
                )

    def test_q4_dynamic_nano_candidate_d_and_2b_preservation(self):
        manifest = load_manifest(COHERE_ASR_V2_MANIFEST_PATH)

        # Nano (24L encoder + 4L decoder = 28): CTC stem 0..=8 -> 5b, middle 9..=22 -> 4b, final 23 -> 6b.
        nano_keys = _inventory_keys(24, 4)
        nano_cls = classify_keys(nano_keys, manifest)
        nano_plan = resolve_precision_plan(
            nano_cls, manifest, preset="q4-dynamic", num_hidden_layers=28
        )
        for layer_idx in range(24):
            expected_bits = 5 if layer_idx <= 8 else (6 if layer_idx == 23 else 4)
            for sub in ("feed_forward1", "feed_forward2"):
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    key = f"encoder.layers.{layer_idx}.{sub}.{proj}.weight"
                    self.assertEqual(
                        nano_plan.bits_by_key[key],
                        expected_bits,
                        f"unexpected bits for Nano {key}",
                    )
        self.assertEqual(nano_plan.bits_by_key["encoder.layers.0.self_attn.linear_q.weight"], 6)
        self.assertEqual(nano_plan.bits_by_key["transf_decoder._decoder.layers.0.ffn.gate_proj.weight"], 8)

        # 2.0 (48L encoder + 8L decoder = 56): keeps all encoder FFNs at 4b.
        v2_keys = _inventory_keys(48, 8)
        v2_cls = classify_keys(v2_keys, manifest)
        v2_plan = resolve_precision_plan(
            v2_cls, manifest, preset="q4-dynamic", num_hidden_layers=56
        )
        for layer_idx in (0, 8, 23, 47):
            key = f"encoder.layers.{layer_idx}.feed_forward1.gate_proj.weight"
            self.assertEqual(v2_plan.bits_by_key[key], 4, f"unexpected bits for 2.0 {key}")

        # Explicit encoder_hidden_size <= 1024 gate and custom word_timestamp_layer.
        base_bits, compact_rules = build_dynamic_preset_rules(
            "q4-dynamic",
            encoder_num_layers=16,
            encoder_hidden_size=768,
            word_timestamp_layer=6,
        )
        self.assertEqual(base_bits, 4)
        rule_map = {r.pattern: r.bits for r in compact_rules}
        self.assertEqual(rule_map["encoder.layers.6.feed_forward*.*_proj.weight"], 5)
        self.assertNotIn("encoder.layers.7.feed_forward*.*_proj.weight", rule_map)
        self.assertEqual(rule_map["encoder.layers.15.feed_forward*.*_proj.weight"], 6)

        _, large_rules = build_dynamic_preset_rules(
            "q4-dynamic",
            encoder_num_layers=48,
            encoder_hidden_size=1280,
            word_timestamp_layer=8,
        )
        self.assertFalse(
            any("feed_forward" in r.pattern for r in large_rules),
            "large encoder (D > 1024) should not receive compact CTC-stem FFN overrides",
        )

        # Verify --preserve-sensitive sensitive / trunk protect CTC stem and ONLY the
        # real final encoder layer from config (layer 23 on 24L Nano, layer 47 on 48L 2.0;
        # interior layer 23 on 48L 2.0 must NOT be spuriously promoted!).
        nano_cfg = _make_config(
            enc_layers=24, enc_hidden=768, dec_layers=4, word_timestamp_layer=8
        )
        v2_cfg = _make_config(
            enc_layers=48, enc_hidden=1280, dec_layers=8, word_timestamp_layer=8
        )

        # Compact non-Nano geometry (e.g. 16L, D=768, word_timestamp_layer=6) via config.
        compact_16_cfg = _make_config(
            enc_layers=16, enc_hidden=768, dec_layers=2, word_timestamp_layer=6
        )
        compact_16_cls = classify_keys(_inventory_keys(16, 2), manifest)
        compact_16_plan = resolve_precision_plan(
            compact_16_cls,
            manifest,
            preset="q4-dynamic",
            num_hidden_layers=18,
            config=compact_16_cfg,
        )
        self.assertEqual(
            compact_16_plan.bits_by_key["encoder.layers.6.feed_forward1.gate_proj.weight"], 5
        )
        self.assertEqual(
            compact_16_plan.bits_by_key["encoder.layers.7.feed_forward1.gate_proj.weight"], 4
        )
        self.assertEqual(
            compact_16_plan.bits_by_key["encoder.layers.15.feed_forward1.gate_proj.weight"], 6
        )

        sens_plan = resolve_precision_plan(
            nano_cls,
            manifest,
            preset="q4-dynamic",
            preserve_sensitive="sensitive",
            num_hidden_layers=28,
            config=nano_cfg,
        )
        self.assertEqual(sens_plan.bits_by_key["encoder.layers.8.feed_forward1.down_proj.weight"], 6)
        self.assertEqual(sens_plan.bits_by_key["encoder.layers.23.feed_forward2.down_proj.weight"], 6)
        self.assertEqual(sens_plan.bits_by_key["encoder.layers.12.feed_forward1.down_proj.weight"], 4)

        v2_sens_plan = resolve_precision_plan(
            v2_cls,
            manifest,
            preset="q4-dynamic",
            preserve_sensitive="sensitive",
            num_hidden_layers=56,
            config=v2_cfg,
        )
        self.assertEqual(v2_sens_plan.bits_by_key["encoder.layers.8.feed_forward1.down_proj.weight"], 6)
        self.assertEqual(v2_sens_plan.bits_by_key["encoder.layers.47.feed_forward2.down_proj.weight"], 6)
        self.assertEqual(
            v2_sens_plan.bits_by_key["encoder.layers.23.feed_forward2.down_proj.weight"],
            4,
            "interior layer 23 on 48-layer 2.0 must NOT be promoted by --preserve-sensitive sensitive",
        )

        trunk_plan = resolve_precision_plan(
            v2_cls,
            manifest,
            preset="q4-dynamic",
            preserve_sensitive="trunk",
            num_hidden_layers=56,
            config=v2_cfg,
        )
        self.assertEqual(trunk_plan.bits_by_key["encoder.layers.8.feed_forward1.down_proj.weight"], 8)
        self.assertEqual(trunk_plan.bits_by_key["encoder.layers.47.feed_forward2.down_proj.weight"], 8)
        self.assertEqual(
            trunk_plan.bits_by_key["encoder.layers.23.feed_forward2.down_proj.weight"],
            4,
            "interior layer 23 on 48-layer 2.0 must NOT be promoted by --preserve-sensitive trunk",
        )
        self.assertEqual(trunk_plan.bits_by_key["encoder.layers.20.feed_forward1.down_proj.weight"], 4)

    def test_validate_negative_controls(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            out = Path(tmp) / "out"
            _build_mini_cohere_checkpoint(src)
            convert_model(src, out, preset="q4-dynamic", quantize_backend="stdlib")
            self.assertEqual(validate_output(out), ())

            # Missing nested alignment_tokenizer/tokenizer.json
            align_tok = out / "alignment_tokenizer" / "tokenizer.json"
            saved_tok = align_tok.read_text(encoding="utf-8")
            align_tok.unlink()
            findings = validate_output(out)
            self.assertTrue(
                any("alignment_tokenizer/tokenizer.json" in str(f) for f in findings),
                f"expected missing alignment_tokenizer finding, got {findings}",
            )
            align_tok.write_text(saved_tok, encoding="utf-8")

            # Corrupt alignment_tokenizer/tokenizer_config.json
            align_cfg = out / "alignment_tokenizer" / "tokenizer_config.json"
            saved_cfg = align_cfg.read_text(encoding="utf-8")
            align_cfg.write_text("{not-json", encoding="utf-8")
            findings = validate_output(out)
            self.assertTrue(
                any("alignment_tokenizer/tokenizer_config.json" in str(f) for f in findings),
                f"expected unreadable alignment_tokenizer_config finding, got {findings}",
            )
            align_cfg.write_text(saved_cfg, encoding="utf-8")

            # Bad config.json (mismatched encoder_hidden_size)
            cfg_path = out / "config.json"
            saved_model_cfg = cfg_path.read_text(encoding="utf-8")
            bad_cfg = json.loads(saved_model_cfg)
            bad_cfg["decoder_config"]["encoder_hidden_size"] = 999
            cfg_path.write_text(json.dumps(bad_cfg), encoding="utf-8")
            findings = validate_output(out)
            self.assertTrue(
                any("encoder_hidden_size" in str(f) for f in findings),
                f"expected config mismatch finding, got {findings}",
            )
            cfg_path.write_text(saved_model_cfg, encoding="utf-8")

            # Un-squeezed 3D pointwise_conv & missing .bias/.biases caught by check_emitted_tensors / validator
            bad_tensors = {
                "encoder.layers.0.conv.pointwise_conv1.weight": (
                    "model.safetensors",
                    "BF16",
                    128 * 64 * 2,
                    (128, 64, 1),
                ),
                "aux_ctc.heads.8.net.1.weight": (
                    "model.safetensors",
                    "U32",
                    64,
                    (64, 1),
                ),
            }
            tensor_findings = check_emitted_tensors(bad_tensors)
            self.assertTrue(
                any("pointwise_conv1" in key for _, key, _ in tensor_findings),
                f"expected 3D pointwise_conv finding, got {tensor_findings}",
            )
            self.assertTrue(
                any("aux_ctc.heads.8.net.1.weight" in key for _, key, _ in tensor_findings),
                f"expected quantized aux_ctc finding, got {tensor_findings}",
            )

            # Missing 1D .bias on pointwise_conv1 caught by validate_output
            shard_name = next(
                p.name for p in out.iterdir() if p.name.endswith(".safetensors")
            )
            hdr = read_header(out / shard_name)
            raw_data = (out / shard_name).read_bytes()[hdr.data_start :]
            entries_no_bias = []
            for entry in hdr.entries:
                if entry.name == "encoder.layers.0.conv.pointwise_conv1.bias":
                    continue
                entries_no_bias.append(
                    (
                        entry.name,
                        entry.dtype,
                        entry.shape,
                        raw_data[entry.relative_start : entry.relative_end],
                    )
                )
            with tempfile.TemporaryDirectory() as tmp2:
                out_nb = Path(tmp2) / "out_no_bias"
                out_nb.mkdir()
                for rel in COHERE_ASR_V2_REQUIRED_RUNTIME_FILES:
                    dst = out_nb / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes((out / rel).read_bytes())
                _write_safetensors(
                    out_nb / shard_name,
                    entries_no_bias,
                    header_pad=0,
                )
                # Pad header to 64B boundary so only the missing .bias fires.
                nb_hdr = read_header(out_nb / shard_name)
                pad_needed = (-nb_hdr.data_start) % ALIGNMENT
                if pad_needed:
                    _write_safetensors(
                        out_nb / shard_name,
                        entries_no_bias,
                        header_pad=pad_needed,
                    )
                for meta_name in ("index.json", "model.safetensors.index.json"):
                    doc = json.loads((out / meta_name).read_text(encoding="utf-8"))
                    doc["weight_map"].pop(
                        "encoder.layers.0.conv.pointwise_conv1.bias", None
                    )
                    (out_nb / meta_name).write_text(
                        json.dumps(doc, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8",
                    )
                nb_findings = validate_output(out_nb)
                self.assertTrue(
                    any("pointwise_conv1.bias" in str(f) for f in nb_findings),
                    f"expected missing pointwise_conv1.bias finding, got {nb_findings}",
                )

    def test_upload_renders_asr_model_card(self):
        card = render_model_card(
            source_label="CohereLabs/cohere-transcribe-2.0",
            quantization={
                "mode": "affine",
                "bits": 4,
                "group_size": 64,
                "overrides": {
                    "encoder.layers.0.conv.pointwise_conv1": {"bits": 6, "group_size": 64},
                    "transf_decoder._decoder.layers.0.ffn.gate_proj": {"bits": 8, "group_size": 64},
                },
            },
            method="rtn",
            preset="q4-dynamic",
            repo_id="gpustack/Cohere-Transcribe-2.0-MLX-4bit-dynamic",
            source_license="apache-2.0",
            model_type="cohere_asr_v2",
            total_size=1200 * 1024 * 1024,
            shard_count=1,
        )
        self.assertIn("pipeline_tag: automatic-speech-recognition", card)
        self.assertIn("license: apache-2.0", card)
        self.assertIn("  - CohereLabs/cohere-transcribe-2.0", card)
        self.assertIn("base_model_relation: quantized", card)
        self.assertIn("  - asr", card)
        self.assertIn("  - speech-recognition", card)
        self.assertNotIn("  - mlx-lm", card)
        self.assertNotIn("  - mlx-vlm", card)
        self.assertIn("POST /v1/audio/transcriptions", card)
        self.assertIn("POST /v1/audio/alignments", card)
        self.assertIn("genie transcribe --model-hf gpustack/Cohere-Transcribe-2.0-MLX-4bit-dynamic", card)
        self.assertNotIn("genie generate", card)
        self.assertNotIn("/Users/", card)
        self.assertNotIn("/home/", card)
        self.assertNotIn("/tmp/", card)

    def test_check_emitted_tensors_rejects_quantized_norms_and_preserved_biases(self):
        # Negative controls matching manifest_cohere_asr_v2.toml preserve rules:
        # all *norm*.weight, feed_forward{1,2}.*.bias, self_attn.linear_out.bias,
        # and conv.pointwise_conv{1,2}.bias must remain BF16/F32 without quant companions.
        protected_tensors = [
            "encoder.layers.0.norm_self_att.weight",
            "encoder.layers.0.self_attn.q_norm.weight",
            "encoder.layers.0.self_attn.k_norm.weight",
            "transf_decoder._decoder.layers.0.self_norm.weight",
            "transf_decoder._decoder.layers.0.cross_attention.q_norm.weight",
            "encoder.layers.0.feed_forward1.down_proj.bias",
            "encoder.layers.0.feed_forward2.gate_proj.bias",
            "encoder.layers.0.self_attn.linear_out.bias",
            "encoder.layers.0.conv.pointwise_conv1.bias",
        ]
        for key in protected_tensors:
            findings = check_emitted_tensors(
                {key: ("model-00001.safetensors", "U32", 128, (32,))}
            )
            self.assertTrue(
                any(key in str(f) and "BF16 or F32" in str(f) for f in findings),
                f"expected BF16 preservation rejection for quantized '{key}', got {findings}",
            )

        # Quantized companions (.scales/.biases) on a BF16 norm weight must also be rejected.
        companion_findings = check_emitted_tensors({
            "encoder.layers.0.norm_conv.weight": ("model-00001.safetensors", "BF16", 128, (64,)),
            "encoder.layers.0.norm_conv.scales": ("model-00001.safetensors", "BF16", 2, (1,)),
        })
        self.assertTrue(
            any("unexpected quantized companion" in str(f) for f in companion_findings),
            f"expected companion rejection, got {companion_findings}",
        )


if __name__ == "__main__":
    unittest.main()
