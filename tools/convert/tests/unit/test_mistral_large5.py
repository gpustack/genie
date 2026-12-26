"""Offline stdlib-only unit and negative-control tests for `mistral_large5` conversion."""

from __future__ import annotations

import base64
import json
import struct
import tempfile
import unittest
from pathlib import Path

from convert.convert.drive import DriveError, convert_model
from convert.convert.models import ConfigError
from convert.convert.models.mistral_large5 import (
    MISTRAL_LARGE5_ARCHITECTURE,
    MISTRAL_LARGE5_MODEL_TYPE,
    apply_fp8_qscale_rounding_bf16,
    parse_hybrid_layer_pattern,
    permute_interleaved_to_neox_rows,
    synthesize_config_from_params,
    synthesize_tekken_tokenizer,
    validate_mistral_large5_config,
)
from convert.convert.nvfp4 import f32_to_fp8_e4m3, fp8_e4m3_to_f32
from convert.convert.profile import load_config
from convert.convert.quantize import bf16_u16_to_f32, f32_to_bf16_u16
from convert.convert.reader import read_header, read_payload
from convert.convert.validate import validate_output

FULL_72_PATTERN = (
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
)


def _bf16_bytes(values: list[float]) -> bytes:
    return struct.pack(f"<{len(values)}H", *(f32_to_bf16_u16(v) for v in values))


def _f32_bytes(values: list[float]) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def _write_safetensors(
    path: Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]]
) -> None:
    header: dict[str, dict] = {}
    body = bytearray()
    offset = 0
    for name in sorted(tensors):
        dtype, shape, data = tensors[name]
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(data)],
        }
        body.extend(data)
        offset += len(data)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(header_bytes) - 8) % 64
    header_bytes += b" " * pad
    path.write_bytes(len(header_bytes).to_bytes(8, "little") + header_bytes + bytes(body))


def _build_synthetic_tekken(path: Path, *, num_special: int = 1000) -> None:
    specials = [
        {"rank": 0, "token_str": "<unk>", "is_control": True},
        {"rank": 1, "token_str": "<s>", "is_control": True},
        {"rank": 2, "token_str": "</s>", "is_control": True},
        {"rank": 3, "token_str": "[INST]", "is_control": True},
        {"rank": 4, "token_str": "[/INST]", "is_control": True},
        {"rank": 5, "token_str": "[AVAILABLE_TOOLS]", "is_control": True},
        {"rank": 6, "token_str": "[/AVAILABLE_TOOLS]", "is_control": True},
        {"rank": 7, "token_str": "[TOOL_RESULTS]", "is_control": True},
        {"rank": 8, "token_str": "[/TOOL_RESULTS]", "is_control": True},
        {"rank": 9, "token_str": "[TOOL_CALLS]", "is_control": True},
        {"rank": 10, "token_str": "[IMG]", "is_control": True},
        {"rank": 11, "token_str": "<pad>", "is_control": True},
        {"rank": 12, "token_str": "[IMG_BREAK]", "is_control": True},
        {"rank": 13, "token_str": "[IMG_END]", "is_control": True},
        {"rank": 17, "token_str": "[SYSTEM_PROMPT]", "is_control": True},
        {"rank": 18, "token_str": "[/SYSTEM_PROMPT]", "is_control": True},
        {"rank": 34, "token_str": "[THINK]", "is_control": True},
        {"rank": 35, "token_str": "[/THINK]", "is_control": True},
    ]
    vocab = []
    for b in range(256):
        vocab.append(
            {
                "rank": b,
                "token_bytes": base64.b64encode(bytes([b])).decode("ascii"),
            }
        )
    # Add a few multi-byte merges at ranks 256, 257, 258
    for idx, token_bytes in enumerate((b"th", b"he", b"the"), start=256):
        vocab.append(
            {
                "rank": idx,
                "token_bytes": base64.b64encode(token_bytes).decode("ascii"),
            }
        )
    doc = {
        "config": {
            "pattern": r"\p{L}+|\p{N}+|\s+|.",
            "num_vocab_tokens": num_special + len(vocab),
            "default_vocab_size": num_special + len(vocab),
            "default_num_special_tokens": num_special,
            "version": "n4-v6",
        },
        "vocab": vocab,
        "special_tokens": specials,
    }
    path.write_text(json.dumps(doc), encoding="utf-8")


def _build_synthetic_megatron_checkpoint(
    root: Path,
    *,
    poison_mxfp4_scale: bool = False,
    include_qscale: bool = True,
) -> tuple[Path, dict[str, bytes]]:
    """Build a small synthetic Megatron `mistral_large5` checkpoint (`M-M*E`, 3 folded layers)."""
    root.mkdir(parents=True, exist_ok=True)

    # Small valid dimensions divisible by 64 (affine G64) and 32 (MXFP4 G32)
    h = 64
    vocab = 128
    inter = 64
    moe_inter = 64
    latent = 64
    n_experts = 4
    n_heads = 2
    head_dim = 32
    lin_heads = 2
    lin_dk = 32
    lin_dv = 32
    lin_steps = 2
    conv_k = 4
    idx_heads = 2
    idx_dim = 32
    streams = 3
    v_hidden = 64
    v_inter = 64

    params = {
        "dim": h,
        "vocab_size": vocab,
        "hidden_dim": inter,
        "n_heads": n_heads,
        "n_kv_heads": 1,
        "head_dim": head_dim,
        "v_head_dim": head_dim,
        "hybrid_layer_pattern": "M-M*E",
        "num_residual_streams": streams,
        "wide_residual": {"retention": {"init": 0.999, "max_forget": 0.1}},
        "linear_attention": {
            "n_heads": lin_heads,
            "n_v_heads": lin_heads,
            "qk_head_dim": lin_dk,
            "v_head_dim": lin_dv,
            "num_householder": lin_steps,
            "conv_kernel_size": conv_k,
        },
        "moe": {
            "num_experts": n_experts,
            "num_experts_per_tok": 2,
            "latent_size": latent,
            "expert_hidden_dim": moe_inter,
            "n_shared_experts": 1,
            "routed_scaling_factor": 3.16,
            "scoring_func": "sigmoid",
            "norm_topk_prob": True,
            "use_load_balancing_bias": True,
            "router_bias_space": "score",
            "shortcut_moe_pos1": True,
            "activation_tanh_clamp_scale": 16.0,
        },
        "dsa": {
            "topk": 64,
            "n_heads": idx_heads,
            "head_dim": idx_dim,
            "norm_eps": 1e-6,
        },
        "mtp": {"num_layers": 1, "depth": 3, "shortcut_moe": True, "nope": "nope"},
        "vision_encoder": {
            "model_type": "pixtral",
            "hidden_size": v_hidden,
            "intermediate_size": v_inter,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "head_dim": 32,
            "patch_size": 14,
            "max_image_size": 1540,
            "spatial_merge_size": 2,
            "rope_theta": 10000.0,
            "hidden_act": "silu",
            "adapter_bias": False,
        },
        "norm_eps": 1e-5,
        "tie_word_embeddings": False,
    }
    (root / "params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    _build_synthetic_tekken(root / "tekken.json")
    (root / "LICENSE.md").write_text(
        "Mistral 5 Ecosystem Open-Weight License\n", encoding="utf-8"
    )

    tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    expected_mxfp4_raw: dict[str, bytes] = {}

    def _add_bf16(name: str, shape: tuple[int, ...], seed: float = 0.25) -> None:
        count = 1
        for d in shape:
            count *= d
        vals = [seed * (((i % 13) - 6) / 6.0) for i in range(count)]
        tensors[name] = ("BF16", shape, _bf16_bytes(vals))

    def _add_bf16_with_qscale(name: str, shape: tuple[int, int]) -> None:
        _add_bf16(name, shape, seed=0.5)
        if include_qscale:
            rows, cols = shape
            qscale_name = name[: -len(".weight")] + ".qscale_weight"
            tensors[qscale_name] = (
                "F32",
                (rows, cols // 32),
                _f32_bytes([0.125] * (rows * (cols // 32))),
            )

    def _add_f32(name: str, shape: tuple[int, ...], val: float = 0.1) -> None:
        count = 1
        for d in shape:
            count *= d
        tensors[name] = ("F32", shape, _f32_bytes([val] * count))

    def _add_experts(prefix: str, canon_prefix: str) -> None:
        for proj, out_f, in_f in (("w1", moe_inter, latent), ("w2", latent, moe_inter)):
            w_all = bytearray()
            s_all = bytearray()
            for eid in range(n_experts):
                w_bytes = bytes(((eid * 17 + i * 7 + 3) % 251) for i in range(out_f * (in_f // 2)))
                s_bytes = bytearray(126 + ((eid + i) % 3) for i in range(out_f * (in_f // 32)))
                if poison_mxfp4_scale and eid == n_experts - 1 and proj == "w1":
                    s_bytes[0] = 0xFF
                s_final = bytes(s_bytes)
                tensors[f"{prefix}.experts.{eid}.{proj}.weight"] = (
                    "U8",
                    (out_f, in_f // 2),
                    w_bytes,
                )
                tensors[f"{prefix}.experts.{eid}.{proj}.qscale_weight"] = (
                    "U8",
                    (out_f, in_f // 32),
                    s_final,
                )
                w_all.extend(w_bytes)
                s_all.extend(s_final)
            expected_mxfp4_raw[f"{canon_prefix}.switch_mlp.{proj}.weight"] = bytes(w_all)
            expected_mxfp4_raw[f"{canon_prefix}.switch_mlp.{proj}.scales"] = bytes(s_all)

    # Top-level text trunk
    _add_bf16("tok_embeddings.weight", (vocab, h))
    _add_bf16("output.weight", (vocab, h))
    _add_bf16("norm.weight", (h,), seed=1.0)
    _add_f32("wide_residual_readout.read_logit", (streams,), val=0.2)

    q_ch = lin_heads * lin_dk
    k_ch = lin_heads * lin_steps * lin_dk
    v_ch = lin_heads * lin_steps * lin_dv
    gate_ch = lin_heads * lin_dv

    # Sublayer 0: M (linear attn -> folded L0)
    # Sublayer 1: - (dense FFN -> folded L0)
    # Sublayer 2: M (linear attn -> folded L1, ffn=none)
    # Sublayer 3: * (full attn -> folded L2)
    # Sublayer 4: E (MoE FFN -> folded L2)
    for sub in (0, 2):
        _add_f32(f"layers.{sub}.reader.read_logit", (streams,))
        _add_f32(f"layers.{sub}.writer.write_logit", (streams,))
        _add_f32(f"layers.{sub}.writer.discount.retention_logit", (streams,))
        _add_bf16(f"layers.{sub}.attention_norm.weight", (h,), seed=1.0)
        _add_bf16_with_qscale(f"layers.{sub}.attention.wq.weight", (q_ch, h))
        _add_bf16_with_qscale(f"layers.{sub}.attention.wk.weight", (k_ch, h))
        _add_bf16_with_qscale(f"layers.{sub}.attention.wv.weight", (v_ch, h))
        _add_bf16_with_qscale(f"layers.{sub}.attention.wo_gate.weight", (gate_ch, h))
        _add_bf16(f"layers.{sub}.attention.w_decay.weight", (lin_heads, h))
        _add_bf16(f"layers.{sub}.attention.w_beta.weight", (lin_heads * lin_steps, h))
        _add_bf16(f"layers.{sub}.attention.q_conv1d.weight", (q_ch, 1, conv_k))
        _add_bf16(f"layers.{sub}.attention.k_conv1d.weight", (k_ch, 1, conv_k))
        _add_bf16(f"layers.{sub}.attention.v_conv1d.weight", (v_ch, 1, conv_k))
        _add_f32(f"layers.{sub}.attention.A_log", (lin_heads,))
        _add_f32(f"layers.{sub}.attention.dt_bias", (lin_heads,))
        _add_bf16(f"layers.{sub}.attention.o_norm.weight", (gate_ch,), seed=1.0)
        _add_bf16_with_qscale(f"layers.{sub}.attention.wo.weight", (h, gate_ch))

    # Sublayer 1: dense FFN (folded L0)
    _add_f32("layers.1.reader.read_logit", (streams,))
    _add_f32("layers.1.writer.write_logit", (streams,))
    _add_f32("layers.1.writer.discount.retention_logit", (streams,))
    _add_bf16("layers.1.ffn_norm.weight", (h,), seed=1.0)
    _add_bf16_with_qscale("layers.1.feed_forward.w1.weight", (inter, h))
    _add_bf16_with_qscale("layers.1.feed_forward.w2.weight", (h, inter))

    # Sublayer 3: full Sparse-MQA + DSA indexer (folded L2)
    _add_f32("layers.3.reader.read_logit", (streams,))
    _add_f32("layers.3.writer.write_logit", (streams,))
    _add_f32("layers.3.writer.discount.retention_logit", (streams,))
    _add_bf16("layers.3.attention_norm.weight", (h,), seed=1.0)
    _add_bf16_with_qscale("layers.3.attention.wq.weight", (n_heads * head_dim, h))
    _add_bf16_with_qscale("layers.3.attention.wk.weight", (head_dim, h))
    _add_bf16_with_qscale("layers.3.attention.wv.weight", (head_dim, h))
    _add_bf16_with_qscale("layers.3.attention.wo.weight", (h, n_heads * head_dim))
    _add_bf16_with_qscale("layers.3.attention.indexer.wq_b.weight", (idx_heads * idx_dim, h))
    _add_bf16("layers.3.attention.indexer.wk.weight", (idx_dim, h))
    _add_bf16("layers.3.attention.indexer.weights_proj.weight", (idx_heads, h))
    _add_bf16("layers.3.attention.indexer.q_input_norm.weight", (h,), seed=1.0)
    _add_bf16("layers.3.attention.indexer.q_input_norm.bias", (h,), seed=0.0)
    _add_bf16("layers.3.attention.indexer.k_norm.weight", (idx_dim,), seed=1.0)
    _add_bf16("layers.3.attention.indexer.k_norm.bias", (idx_dim,), seed=0.0)

    # Sublayer 4: LatentMoE (folded L2)
    _add_f32("layers.4.reader.read_logit", (streams,))
    _add_f32("layers.4.writer.write_logit", (streams,))
    _add_f32("layers.4.writer.discount.retention_logit", (streams,))
    _add_bf16("layers.4.ffn_norm.weight", (h,), seed=1.0)
    _add_f32("layers.4.shortcut_reader.read_logit", (streams,))
    _add_bf16("layers.4.shortcut_norm.weight", (h,), seed=1.0)
    _add_bf16("layers.4.feed_forward.gate.weight", (n_experts, h))
    _add_f32("layers.4.feed_forward.router_biases", (n_experts,))
    _add_bf16_with_qscale("layers.4.feed_forward.routed_expert_down_proj.weight", (latent, h))
    _add_bf16("layers.4.feed_forward.routed_expert_norm.weight", (latent,), seed=1.0)
    _add_bf16_with_qscale("layers.4.feed_forward.routed_expert_up_proj.weight", (h, latent))
    _add_bf16_with_qscale("layers.4.feed_forward.shared_experts.w1.weight", (inter, h))
    _add_bf16_with_qscale("layers.4.feed_forward.shared_experts.w2.weight", (h, inter))
    _add_experts("layers.4.feed_forward", "language_model.model.layers.2.mlp")

    # Native MTP (`mtp_layers.0.*`)
    _add_bf16("mtp_layers.0.eagle_linear.weight", (h, 2 * h))
    _add_bf16("mtp_layers.0.norm_e.weight", (h,), seed=1.0)
    _add_bf16("mtp_layers.0.norm_h.weight", (h,), seed=1.0)
    _add_bf16("mtp_layers.0.norm.weight", (h,), seed=1.0)
    _add_bf16("mtp_layers.0.attention_norm.weight", (h,), seed=1.0)
    _add_bf16("mtp_layers.0.ffn_norm.weight", (h,), seed=1.0)
    _add_bf16("mtp_layers.0.attention.qkv_proj.weight", ((n_heads + 2) * head_dim, h))
    _add_bf16("mtp_layers.0.attention.wo.weight", (h, n_heads * head_dim))
    _add_bf16("mtp_layers.0.attention.indexer.wq_b.weight", (idx_heads * idx_dim, h))
    _add_bf16("mtp_layers.0.attention.indexer.wk.weight", (idx_dim, h))
    _add_bf16("mtp_layers.0.attention.indexer.weights_proj.weight", (idx_heads, h))
    _add_bf16("mtp_layers.0.attention.indexer.q_input_norm.weight", (h,), seed=1.0)
    _add_bf16("mtp_layers.0.attention.indexer.q_input_norm.bias", (h,), seed=0.0)
    _add_bf16("mtp_layers.0.attention.indexer.k_norm.weight", (idx_dim,), seed=1.0)
    _add_bf16("mtp_layers.0.attention.indexer.k_norm.bias", (idx_dim,), seed=0.0)
    _add_bf16("mtp_layers.0.shortcut_norm.weight", (h,), seed=1.0)
    _add_bf16("mtp_layers.0.feed_forward.gate.weight", (n_experts, h))
    _add_f32("mtp_layers.0.feed_forward.router_biases", (n_experts,))
    _add_bf16("mtp_layers.0.feed_forward.routed_expert_down_proj.weight", (latent, h))
    _add_bf16("mtp_layers.0.feed_forward.routed_expert_norm.weight", (latent,), seed=1.0)
    _add_bf16("mtp_layers.0.feed_forward.routed_expert_up_proj.weight", (h, latent))
    _add_bf16("mtp_layers.0.feed_forward.shared_experts.w1.weight", (inter, h))
    _add_bf16("mtp_layers.0.feed_forward.shared_experts.w2.weight", (h, inter))
    _add_experts("mtp_layers.0.feed_forward", "language_model.mtp.layers.0.mlp")

    # Pixtral vision tower + multimodal projector (1 layer)
    _add_bf16("vision_encoder.patch_conv.weight", (v_hidden, 3, 14, 14))
    _add_bf16("vision_encoder.ln_pre.weight", (v_hidden,), seed=1.0)
    _add_bf16("vision_encoder.transformer.layers.0.attention_norm.weight", (v_hidden,), seed=0.05)
    _add_bf16("vision_encoder.transformer.layers.0.attention.wq.weight", (v_hidden, v_hidden))
    _add_bf16("vision_encoder.transformer.layers.0.attention.wk.weight", (v_hidden, v_hidden))
    _add_bf16("vision_encoder.transformer.layers.0.attention.wv.weight", (v_hidden, v_hidden))
    _add_bf16("vision_encoder.transformer.layers.0.attention.wo.weight", (v_hidden, v_hidden))
    _add_bf16("vision_encoder.transformer.layers.0.ffn_norm.weight", (v_hidden,), seed=1.0)
    _add_bf16("vision_encoder.transformer.layers.0.feed_forward.w1.weight", (v_inter, v_hidden))
    _add_bf16("vision_encoder.transformer.layers.0.feed_forward.w3.weight", (v_inter, v_hidden))
    _add_bf16("vision_encoder.transformer.layers.0.feed_forward.w2.weight", (v_hidden, v_inter))
    _add_bf16("pre_mm_projector_norm.weight", (v_hidden,), seed=1.0)
    _add_bf16("patch_merger.merging_layer.weight", (v_hidden, v_hidden * 4))
    _add_bf16("vision_language_adapter.w_in.weight", (h, v_hidden))
    _add_bf16("vision_language_adapter.w_out.weight", (h, h))

    shard_name = "consolidated-00001-of-00001.safetensors"
    _write_safetensors(root / shard_name, tensors)
    index_doc = {
        "metadata": {"total_size": sum(len(v[2]) for v in tensors.values())},
        "weight_map": {k: shard_name for k in sorted(tensors)},
    }
    (root / "consolidated.safetensors.index.json").write_text(
        json.dumps(index_doc, indent=2), encoding="utf-8"
    )
    return root, expected_mxfp4_raw


class MistralLarge5PatternAndConfigTest(unittest.TestCase):
    def test_72_sublayer_pattern_folds_deterministically_to_40_layers(self) -> None:
        folded, layer_types, ffn_types = parse_hybrid_layer_pattern(FULL_72_PATTERN)
        self.assertEqual(len(FULL_72_PATTERN), 72)
        self.assertEqual(len(folded), 40)
        self.assertEqual(layer_types.count("linear_attention"), 32)
        self.assertEqual(layer_types.count("full_attention"), 8)
        self.assertEqual(ffn_types.count("moe"), 28)
        self.assertEqual(ffn_types.count("dense"), 4)
        self.assertEqual(ffn_types.count("none"), 8)
        # First 4 folded layers: M-, M-, M, *E
        self.assertEqual(layer_types[:4], ["linear_attention", "linear_attention", "linear_attention", "full_attention"])
        self.assertEqual(ffn_types[:4], ["dense", "dense", "none", "moe"])

    def test_params_json_synthesis_and_load_config_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "megatron"
            _build_synthetic_megatron_checkpoint(src)
            # load_config(src / "config.json") falls back to params.json cleanly
            cfg = load_config(src / "config.json")
            self.assertEqual(cfg["architectures"], [MISTRAL_LARGE5_ARCHITECTURE])
            self.assertEqual(cfg["model_type"], MISTRAL_LARGE5_MODEL_TYPE)
            self.assertEqual(cfg["text_config"]["num_hidden_layers"], 3)
            self.assertEqual(cfg["text_config"]["layer_types"], ["linear_attention", "linear_attention", "full_attention"])
            self.assertEqual(cfg["text_config"]["ffn_layer_types"], ["dense", "none", "moe"])
            self.assertEqual(cfg["vision_config"]["model_type"], "pixtral")

    def test_validate_config_rejects_invalid_variants(self) -> None:
        base = synthesize_config_from_params(
            {
                "dim": 64,
                "vocab_size": 128,
                "hybrid_layer_pattern": "M-M*E",
                "num_residual_streams": 3,
                "moe": {"num_experts": 4, "num_experts_per_tok": 2, "latent_size": 64},
            }
        )
        validate_mistral_large5_config(base)

        bad_tie = json.loads(json.dumps(base))
        bad_tie["text_config"]["tie_word_embeddings"] = True
        with self.assertRaises(ConfigError):
            validate_mistral_large5_config(bad_tie)

        bad_kv = json.loads(json.dumps(base))
        bad_kv["text_config"]["num_key_value_heads"] = 2
        with self.assertRaises(ConfigError):
            validate_mistral_large5_config(bad_kv)

        bad_ffn = json.loads(json.dumps(base))
        bad_ffn["text_config"]["ffn_layer_types"][0] = "invalid"
        with self.assertRaises(ConfigError):
            validate_mistral_large5_config(bad_ffn)


class MistralLarge5TekkenAndQscaleTest(unittest.TestCase):
    def test_tekken_synthesis_preserves_all_1000_special_slots_and_bpe_offset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp) / "tekken.json"
            _build_synthetic_tekken(tpath, num_special=1000)
            tok_json, tok_cfg = synthesize_tekken_tokenizer(tpath)

            self.assertEqual(len(tok_json["added_tokens"]), 1000)
            vocab = tok_json["model"]["vocab"]
            self.assertEqual(vocab["<unk>"], 0)
            self.assertEqual(vocab["<s>"], 1)
            self.assertEqual(vocab["</s>"], 2)
            self.assertEqual(vocab["[IMG]"], 10)
            self.assertEqual(vocab["<pad>"], 11)
            self.assertEqual(vocab["[IMG_BREAK]"], 12)
            self.assertEqual(vocab["[IMG_END]"], 13)
            self.assertEqual(vocab["[THINK]"], 34)
            self.assertEqual(vocab["[/THINK]"], 35)
            # Slot 999 (DFlash2 mask_token_id) preserved deterministically
            self.assertEqual(vocab["<SPECIAL_999>"], 999)
            self.assertEqual(tok_json["added_tokens"][999]["id"], 999)
            self.assertEqual(tok_json["added_tokens"][999]["content"], "<SPECIAL_999>")
            # BPE rank 0..255 + merges start at exact +1000 offset
            self.assertEqual(vocab["a"], 1000 + ord("a"))
            self.assertEqual(vocab["th"], 1000 + 256)
            self.assertEqual(vocab["he"], 1000 + 257)
            self.assertEqual(vocab["the"], 1000 + 258)
            self.assertIn(["t", "h"], tok_json["model"]["merges"])
            self.assertIn(["th", "e"], tok_json["model"]["merges"])
            self.assertEqual(tok_cfg["bos_token"], "<s>")
            self.assertEqual(tok_cfg["eos_token"], "</s>")
            self.assertEqual(tok_cfg["pad_token"], "<pad>")
            self.assertNotIn("auto_map", tok_cfg)

    def test_fp8_qscale_rounding_matches_exact_e4m3fn_reference(self) -> None:
        vals = [0.37 * ((i % 7) - 3) for i in range(64)]
        bf16 = _bf16_bytes(vals)
        scales = [0.25, 0.5]
        rounded = apply_fp8_qscale_rounding_bf16(bf16, _f32_bytes(scales), (1, 64))
        got_u16 = struct.unpack("<64H", rounded)
        for i in range(64):
            s = scales[i // 32]
            w = bf16_u16_to_f32(f32_to_bf16_u16(vals[i]))
            expected = f32_to_bf16_u16(fp8_e4m3_to_f32(f32_to_fp8_e4m3(w / s)) * s)
            self.assertEqual(got_u16[i], expected)


class MistralLarge5ConversionAndNegativeControlTest(unittest.TestCase):
    def test_full_megatron_conversion_lossless_mxfp4_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src, expected_mxfp4 = _build_synthetic_megatron_checkpoint(tmp_path / "src")

            for preset, expected_base_bits in (
                ("q4-dynamic", 4),
                ("q5-dynamic", 5),
                ("q8-dynamic", 8),
            ):
                with self.subTest(preset=preset):
                    out = tmp_path / f"out_{preset}"
                    summary = convert_model(
                        src,
                        out,
                        preset=preset,
                        source_repo="mistralai/NemoChonk-Nano-95B-A7B-Preview",
                        quantize_backend="stdlib",
                    )
                    self.assertEqual(validate_output(out), ())
                    self.assertEqual(summary["quantization"]["mode"], "affine")
                    self.assertEqual(summary["quantization"]["bits"], expected_base_bits)
                    self.assertTrue(summary["mtp"]["retained"])
                    # Verify distinct dynamic precision tiers across q4/q5/q8-dynamic:
                    # q4: boundary Q8 + trunk Q6; q5: boundary Q8 + trunk Q8; q8: boundary BF16 + trunk Q8.
                    embed_key = "language_model.model.embed_tokens.weight"
                    attn_key = "language_model.model.layers.0.self_attn.wqkv_gate"
                    cfg_preview = json.loads((out / "config.json").read_text(encoding="utf-8"))
                    st_preview = json.loads(
                        (out / "model.safetensors.index.json").read_text(encoding="utf-8")
                    )["weight_map"]
                    if preset == "q4-dynamic":
                        self.assertEqual(cfg_preview["quantization"][attn_key]["bits"], 6)
                        self.assertIn("language_model.model.embed_tokens.scales", st_preview)
                    elif preset == "q5-dynamic":
                        self.assertEqual(cfg_preview["quantization"][attn_key]["bits"], 8)
                        self.assertIn("language_model.model.embed_tokens.scales", st_preview)
                    else:
                        self.assertNotIn("language_model.model.embed_tokens.scales", st_preview)
                        embed_hdr = read_header(out / st_preview[embed_key])
                        self.assertEqual(embed_hdr.entry(embed_key).dtype, "BF16")

                    # Runtime & tokenizer synthesis checks
                    for fname in (
                        "config.json",
                        "tokenizer.json",
                        "tokenizer_config.json",
                        "chat_template.jinja",
                        "preprocessor_config.json",
                        "processor_config.json",
                        "LICENSE.md",
                        "README.md",
                    ):
                        self.assertTrue((out / fname).is_file(), f"missing {fname}")
                    self.assertEqual(
                        (out / "LICENSE.md").read_text(encoding="utf-8"),
                        "Mistral 5 Ecosystem Open-Weight License\n",
                    )

                    # Verify lossless byte-for-byte MXFP4 passthrough on trunk + MTP experts
                    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
                    st_idx = json.loads(
                        (out / "model.safetensors.index.json").read_text(encoding="utf-8")
                    )
                    wmap = st_idx["weight_map"]
                    for m_base in (
                        "language_model.model.layers.2.mlp.switch_mlp.w1",
                        "language_model.model.layers.2.mlp.switch_mlp.w2",
                        "language_model.mtp.layers.0.mlp.switch_mlp.w1",
                        "language_model.mtp.layers.0.mlp.switch_mlp.w2",
                    ):
                        self.assertEqual(
                            cfg["quantization"][m_base],
                            {"mode": "mxfp4", "bits": 4, "group_size": 32},
                        )
                        self.assertNotIn(f"{m_base}.biases", wmap)
                        shard_path = out / wmap[f"{m_base}.weight"]
                        hdr = read_header(shard_path)
                        w_entry = hdr.entry(f"{m_base}.weight")
                        s_entry = hdr.entry(f"{m_base}.scales")
                        self.assertEqual(w_entry.dtype, "U32")
                        self.assertEqual(s_entry.dtype, "U8")
                        self.assertEqual(
                            read_payload(shard_path, hdr, w_entry),
                            expected_mxfp4[f"{m_base}.weight"],
                        )
                        self.assertEqual(
                            read_payload(shard_path, hdr, s_entry),
                            expected_mxfp4[f"{m_base}.scales"],
                        )

                    # Vision weights preserved in BF16 and conv1d transposed to [C, K, 1]
                    vis_key = "vision_tower.transformer.layers.0.attention.q_proj.weight"
                    self.assertIn(vis_key, wmap)
                    vis_hdr = read_header(out / wmap[vis_key])
                    self.assertEqual(vis_hdr.entry(vis_key).dtype, "BF16")
                    conv_key = "language_model.model.layers.0.self_attn.conv1d.weight"
                    conv_hdr = read_header(out / wmap[conv_key])
                    self.assertEqual(conv_hdr.entry(conv_key).shape[1:], (4, 1))

    def test_preserve_sensitive_and_speculator_bundling_and_model_card(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src, _ = _build_synthetic_megatron_checkpoint(tmp_path / "src")
            spec_dir = tmp_path / "dflash2"
            spec_dir.mkdir()
            (spec_dir / "config.json").write_text(
                json.dumps({"model_type": "dflash2", "mask_token_id": 999}),
                encoding="utf-8",
            )
            _write_safetensors(
                spec_dir / "model.safetensors",
                {"draft.weight": ("BF16", (4, 4), _bf16_bytes([0.1] * 16))},
            )

            out = tmp_path / "out_spec"
            summary = convert_model(
                src,
                out,
                preset="q4-dynamic",
                preserve_sensitive="non-expert",
                speculator=spec_dir,
                source_repo="mistralai/NemoChonk-Nano-95B-A7B-Preview",
                speculator_source_repo="TensorFold/NemoChonk-Nano-95B-A7B-DFlash2",
                quantize_backend="stdlib",
            )
            self.assertEqual(validate_output(out), ())
            self.assertEqual(
                summary["speculator"]["source"],
                "TensorFold/NemoChonk-Nano-95B-A7B-DFlash2",
            )
            card = (out / "README.md").read_text(encoding="utf-8")
            self.assertIn("mistralai/NemoChonk-Nano-95B-A7B-Preview", card)
            self.assertIn("TensorFold/NemoChonk-Nano-95B-A7B-DFlash2", card)
            self.assertIn("base_model_relation: quantized", card)
            self.assertIn("4-bit OCP MXFP4 (`G32`, lossless)", card)

    def test_negative_control_rejects_source_ue8m0_0xff(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src, _ = _build_synthetic_megatron_checkpoint(
                tmp_path / "src_bad", poison_mxfp4_scale=True
            )
            with self.assertRaises(DriveError) as ctx:
                convert_model(
                    src,
                    tmp_path / "out_bad",
                    preset="q4-dynamic",
                    quantize_backend="stdlib",
                )
            self.assertIn("0xFF", str(ctx.exception))

    def test_negative_controls_in_validate_output_for_mxfp4(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src, _ = _build_synthetic_megatron_checkpoint(tmp_path / "src")
            out = tmp_path / "out_ok"
            convert_model(src, out, preset="q4-dynamic", quantize_backend="stdlib")
            self.assertEqual(validate_output(out), ())

            st_idx = json.loads(
                (out / "model.safetensors.index.json").read_text(encoding="utf-8")
            )
            wmap = st_idx["weight_map"]
            m_base = "language_model.model.layers.2.mlp.switch_mlp.w1"
            shard_name = wmap[f"{m_base}.scales"]
            shard_path = out / shard_name
            orig_bytes = shard_path.read_bytes()

            # 1. Poison one UE8M0 byte to 0xFF in output shard -> validate_output MUST reject
            hdr = read_header(shard_path)
            s_entry = hdr.entry(f"{m_base}.scales")
            poisoned = bytearray(orig_bytes)
            poisoned[hdr.data_start + s_entry.relative_start] = 0xFF
            shard_path.write_bytes(bytes(poisoned))
            findings = validate_output(out)
            self.assertTrue(
                any("0xFF" in f.detail for f in findings),
                f"expected 0xFF finding, got {findings}",
            )
            shard_path.write_bytes(orig_bytes)

            # 2. Invalid mxfp4 override (group_size=64 instead of 32) -> MUST reject
            idx_path = out / "index.json"
            orig_idx = idx_path.read_text(encoding="utf-8")
            bad_idx = json.loads(orig_idx)
            bad_idx["metadata"]["quantization"]["overrides"][m_base] = {
                "mode": "mxfp4",
                "bits": 4,
                "group_size": 64,
            }
            idx_path.write_text(json.dumps(bad_idx, indent=2), encoding="utf-8")
            findings = validate_output(out)
            self.assertTrue(
                any("group_size" in f.detail for f in findings),
                f"expected group_size finding, got {findings}",
            )
            idx_path.write_text(orig_idx, encoding="utf-8")

            # 3. Unexpected `.biases` tensor on an `mxfp4` module -> MUST reject
            orig_st_idx = (out / "model.safetensors.index.json").read_text(encoding="utf-8")
            tensors_map: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
            for entry in hdr.entries:
                tensors_map[entry.name] = (
                    entry.dtype,
                    entry.shape,
                    read_payload(shard_path, hdr, entry),
                )
            b_key = f"{m_base}.biases"
            tensors_map[b_key] = ("U8", s_entry.shape, bytes(s_entry.nbytes))
            _write_safetensors(shard_path, tensors_map)
            upd_idx = json.loads(orig_idx)
            upd_idx["weight_map"][b_key] = shard_name
            upd_idx["metadata"]["total_size"] += s_entry.nbytes
            idx_path.write_text(json.dumps(upd_idx, indent=2), encoding="utf-8")
            upd_st = json.loads(orig_st_idx)
            upd_st["weight_map"][b_key] = shard_name
            upd_st["metadata"]["total_size"] += s_entry.nbytes
            (out / "model.safetensors.index.json").write_text(
                json.dumps(upd_st, indent=2), encoding="utf-8"
            )
            findings = validate_output(out)
            self.assertTrue(
                any(".biases" in f.detail for f in findings),
                f"expected .biases finding, got {findings}",
            )


class RealUpstreamMegatronAndPixtralRopeTest(unittest.TestCase):
    def test_permute_interleaved_to_neox_rows_exact_indices(self) -> None:
        # 2 heads, head_dim = 4, in_features = 2 -> shape (8, 2)
        num_heads = 2
        head_dim = 4
        in_features = 2
        rows_data = [
            _bf16_bytes([float(r), float(r) + 0.5]) for r in range(num_heads * head_dim)
        ]
        permuted = permute_interleaved_to_neox_rows(
            b"".join(rows_data),
            (num_heads * head_dim, in_features),
            num_heads=num_heads,
            item_bytes=2,
        )
        row_bytes = in_features * 2
        got_rows = [
            permuted[i * row_bytes : (i + 1) * row_bytes]
            for i in range(num_heads * head_dim)
        ]
        # Head 0: [0, 2, 1, 3]; Head 1: [4, 6, 5, 7]
        expected_order = [0, 2, 1, 3, 4, 6, 5, 7]
        self.assertEqual(got_rows, [rows_data[idx] for idx in expected_order])

    def test_real_upstream_megatron_schema_keys_rope_and_tekken_v15(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "upstream_megatron"
            src.mkdir()

            h = 64
            vocab = 128
            inter = 64
            moe_inter = 64
            latent = 64
            n_experts = 4
            n_heads = 2
            head_dim = 32
            lin_heads = 2
            lin_dk = 32
            lin_dv = 32
            lin_steps = 2
            conv_k = 4
            idx_heads = 2
            idx_dim = 32
            streams = 3
            v_hidden = 64
            v_heads = 2
            v_head_dim = 32
            v_inter = 64

            # Exact real upstream `params.json` schema
            params = {
                "dim": h,
                "vocab_size": vocab,
                "hidden_dim": inter,
                "n_heads": n_heads,
                "n_kv_heads": 1,
                "head_dim": head_dim,
                "v_head_dim": head_dim,
                "hybrid_layer_pattern": "M-M*E",
                "residual": {
                    "wide_residual": {
                        "num_residuals": streams,
                        "retention": {"init": 0.999, "max_forget": 0.1},
                    }
                },
                "gdp": {
                    "n_qk_heads": lin_heads,
                    "n_v_heads": lin_heads,
                    "qk_head_dim": lin_dk,
                    "v_head_dim": lin_dv,
                    "conv_kernel_size": conv_k,
                    "num_householder": lin_steps,
                    "decay": {"lower_bound": None},
                },
                "moe": {
                    "routed_scale": 3.16,
                    "expert_latent_dim": latent,
                    "expert_hidden_dim": moe_inter,
                    "num_experts": n_experts,
                    "num_experts_per_tok": 2,
                    "num_shared_experts": 1,
                    "renorm_strategy": "NORMALIZED_SIGMOID",
                    "shortcut_moe_pos1": True,
                    "use_load_balancing_bias": True,
                    "router_bias_space": "score",
                },
                "squared_relu_tanh_clamp_scale": 16.0,
                "dsa": {"topk": 2048, "n_heads": idx_heads, "head_dim": idx_dim, "norm_eps": 1e-6},
                "mtp": {"n_layers": 1, "depth": 3, "shortcut_moe": True, "dsa": {"topk": 2048}},
                "vision_encoder": {
                    "max_image_size": 1540,
                    "patch_size": 14,
                    "spatial_merge_size": 2,
                    "hidden_size": v_hidden,
                    "intermediate_size": v_inter,
                    "num_hidden_layers": 1,
                    "num_attention_heads": v_heads,
                    "rope_theta": 10000.0,
                    "adapter_bias": False,
                    "image_token_id": 10,
                    "image_break_token_id": 12,
                    "image_end_token_id": 13,
                },
                "norm_eps": 1e-5,
                "tie_word_embeddings": False,
            }
            (src / "params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")

            # Real tekken.json v15 with 1,000 explicit special_tokens
            specials = [
                {"rank": slot, "token_str": f"<SPECIAL_{slot}>", "is_control": True}
                for slot in range(1000)
            ]
            specials[0]["token_str"] = "<unk>"
            specials[1]["token_str"] = "<s>"
            specials[2]["token_str"] = "</s>"
            specials[10]["token_str"] = "[IMG]"
            specials[11]["token_str"] = "<pad>"
            specials[12]["token_str"] = "[IMG_BREAK]"
            specials[13]["token_str"] = "[IMG_END]"
            vocab_entries = [
                {"rank": b, "token_bytes": base64.b64encode(bytes([b])).decode("ascii")}
                for b in range(256)
            ]
            (src / "tekken.json").write_text(
                json.dumps(
                    {
                        "config": {
                            "pattern": r"\p{L}+|\p{N}+|\s+|.",
                            "num_vocab_tokens": 1256,
                            "default_vocab_size": 1256,
                            "default_num_special_tokens": 1000,
                            "version": "v15",
                        },
                        "vocab": vocab_entries,
                        "special_tokens": specials,
                    }
                ),
                encoding="utf-8",
            )
            (src / "LICENSE.md").write_text("Mistral 5 Ecosystem Open-Weight License\n", encoding="utf-8")

            tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
            expected_mxfp4: dict[str, bytes] = {}

            def _bf16(name: str, shape: tuple[int, ...], seed: float = 0.25) -> None:
                count = 1
                for d in shape:
                    count *= d
                tensors[name] = ("BF16", shape, _bf16_bytes([seed * (((i % 11) - 5) / 5.0) for i in range(count)]))

            def _bf16_qs(name: str, shape: tuple[int, int]) -> None:
                _bf16(name, shape, seed=0.5)
                rows, cols = shape
                tensors[name[: -len(".weight")] + ".qscale_weight"] = (
                    "F32",
                    (rows, cols // 32),
                    _f32_bytes([0.125] * (rows * (cols // 32))),
                )

            def _f32(name: str, shape: tuple[int, ...], val: float = 0.1) -> None:
                count = 1
                for d in shape:
                    count *= d
                tensors[name] = ("F32", shape, _f32_bytes([val] * count))

            def _experts(prefix: str, canon_prefix: str) -> None:
                for proj, out_f, in_f in (("w1", moe_inter, latent), ("w2", latent, moe_inter)):
                    w_all = bytearray()
                    s_all = bytearray()
                    for eid in range(n_experts):
                        wb = bytes(((eid * 23 + i * 5 + 1) % 251) for i in range(out_f * (in_f // 2)))
                        sb = bytes(126 + ((eid + i) % 3) for i in range(out_f * (in_f // 32)))
                        tensors[f"{prefix}.experts.{eid}.{proj}.weight"] = ("U8", (out_f, in_f // 2), wb)
                        tensors[f"{prefix}.experts.{eid}.{proj}.weight_scale"] = ("U8", (out_f, in_f // 32), sb)
                        w_all.extend(wb)
                        s_all.extend(sb)
                    expected_mxfp4[f"{canon_prefix}.switch_mlp.{proj}.weight"] = bytes(w_all)
                    expected_mxfp4[f"{canon_prefix}.switch_mlp.{proj}.scales"] = bytes(s_all)

            _bf16("tok_embeddings.weight", (vocab, h))
            _bf16("output.weight", (vocab, h))
            _bf16("norm.weight", (h,), seed=1.0)
            _f32("wide_residual_readout.read_logit", (streams,))

            q_ch = lin_heads * lin_dk
            k_ch = lin_heads * lin_steps * lin_dk
            v_ch = lin_heads * lin_steps * lin_dv
            gate_ch = lin_heads * lin_dv

            # Sublayers 0 and 2: GDP linear attention (2D conv1d, decay.A_log/dt_bias, attention_connection.*)
            for sub in (0, 2):
                _f32(f"layers.{sub}.attention_connection.reader.read_logit", (streams,))
                _f32(f"layers.{sub}.attention_connection.writer.write_logit", (streams,))
                _f32(f"layers.{sub}.attention_connection.writer.discount.retention_logit", (streams,))
                _bf16(f"layers.{sub}.attention_norm.weight", (h,), seed=1.0)
                _bf16(f"layers.{sub}.attention.wq.weight", (q_ch, h))
                _bf16(f"layers.{sub}.attention.wk.weight", (k_ch, h))
                _bf16(f"layers.{sub}.attention.wv.weight", (v_ch, h))
                _bf16(f"layers.{sub}.attention.wo_gate.weight", (gate_ch, h))
                _bf16(f"layers.{sub}.attention.w_decay.weight", (lin_heads, h))
                _bf16(f"layers.{sub}.attention.w_beta.weight", (lin_heads * lin_steps, h))
                _bf16(f"layers.{sub}.attention.q_conv1d.weight", (q_ch, conv_k))
                _bf16(f"layers.{sub}.attention.k_conv1d.weight", (k_ch, conv_k))
                _bf16(f"layers.{sub}.attention.v_conv1d.weight", (v_ch, conv_k))
                _f32(f"layers.{sub}.attention.decay.A_log", (lin_heads,))
                _f32(f"layers.{sub}.attention.decay.dt_bias", (lin_heads,))
                _bf16(f"layers.{sub}.attention.o_norm.weight", (gate_ch,), seed=1.0)
                _bf16(f"layers.{sub}.attention.wo.weight", (h, gate_ch))

            # Sublayer 1: Dense FFN (`layers.1.ffn.ffn.w{1,2}` + `ffn_connection.*`)
            _f32("layers.1.ffn_connection.reader.read_logit", (streams,))
            _f32("layers.1.ffn_connection.writer.write_logit", (streams,))
            _f32("layers.1.ffn_connection.writer.discount.retention_logit", (streams,))
            _bf16("layers.1.ffn_norm.weight", (h,), seed=1.0)
            _bf16_qs("layers.1.ffn.ffn.w1.weight", (inter, h))
            _bf16_qs("layers.1.ffn.ffn.w2.weight", (h, inter))

            # Sublayer 3: Full Sparse-MQA + DSA indexer AND Shortcut LatentMoE ALREADY MERGED onto `layers.3`!
            _f32("layers.3.attention_connection.reader.read_logit", (streams,))
            _f32("layers.3.attention_connection.writer.write_logit", (streams,))
            _f32("layers.3.attention_connection.writer.discount.retention_logit", (streams,))
            _bf16("layers.3.attention_norm.weight", (h,), seed=1.0)
            _bf16_qs("layers.3.attention.wq.weight", (n_heads * head_dim, h))
            _bf16_qs("layers.3.attention.wk.weight", (head_dim, h))
            _bf16_qs("layers.3.attention.wv.weight", (head_dim, h))
            _bf16_qs("layers.3.attention.wo.weight", (h, n_heads * head_dim))
            _bf16_qs("layers.3.attention.indexer.wq_b.weight", (idx_heads * idx_dim, h))
            _bf16("layers.3.attention.indexer.wk.weight", (idx_dim, h))
            _bf16("layers.3.attention.indexer.weights_proj.weight", (idx_heads, h))
            _bf16("layers.3.attention.indexer.q_input_norm.weight", (h,), seed=1.0)
            _bf16("layers.3.attention.indexer.q_input_norm.bias", (h,), seed=0.0)
            _bf16("layers.3.attention.indexer.k_norm.weight", (idx_dim,), seed=1.0)
            _bf16("layers.3.attention.indexer.k_norm.bias", (idx_dim,), seed=0.0)
            # Merged MoE on `layers.3`
            _f32("layers.3.ffn_connection.reader.read_logit", (streams,))
            _f32("layers.3.ffn_connection.writer.write_logit", (streams,))
            _f32("layers.3.ffn_connection.writer.discount.retention_logit", (streams,))
            _bf16("layers.3.ffn_norm.weight", (h,), seed=1.0)
            _f32("layers.3.shortcut_moe_reader.read_logit", (streams,))
            _bf16("layers.3.shortcut_moe_pre_norm.weight", (h,), seed=1.0)
            _bf16("layers.3.gate.weight", (n_experts, h))
            _f32("layers.3.router_biases", (n_experts,))
            _bf16("layers.3.routed_expert_down_proj.weight", (latent, h))
            _bf16("layers.3.routed_expert_norm.weight", (latent,), seed=1.0)
            _bf16("layers.3.routed_expert_up_proj.weight", (h, latent))
            _bf16_qs("layers.3.shared_experts.w1.weight", (inter, h))
            _bf16_qs("layers.3.shared_experts.w2.weight", (h, inter))
            _experts("layers.3", "language_model.model.layers.2.mlp")

            # Real upstream MTP (`mtp_linear`, `mtp_norm*`, `mtp_layers.0.*`)
            _bf16_qs("mtp_linear.weight", (h, 2 * h))
            _bf16("mtp_norm_e.weight", (h,), seed=1.0)
            _bf16("mtp_norm_h.weight", (h,), seed=1.0)
            _bf16("mtp_norm.weight", (h,), seed=1.0)
            _bf16("mtp_layers.0.attention_norm.weight", (h,), seed=1.0)
            _bf16("mtp_layers.0.ffn_norm.weight", (h,), seed=1.0)
            _bf16_qs("mtp_layers.0.attention.wq.weight", (n_heads * head_dim, h))
            _bf16_qs("mtp_layers.0.attention.wk.weight", (head_dim, h))
            _bf16_qs("mtp_layers.0.attention.wv.weight", (head_dim, h))
            _bf16_qs("mtp_layers.0.attention.wo.weight", (h, n_heads * head_dim))
            _bf16_qs("mtp_layers.0.attention.indexer.wq_b.weight", (idx_heads * idx_dim, h))
            _bf16("mtp_layers.0.attention.indexer.wk.weight", (idx_dim, h))
            _bf16("mtp_layers.0.attention.indexer.weights_proj.weight", (idx_heads, h))
            _bf16("mtp_layers.0.attention.indexer.q_input_norm.weight", (h,), seed=1.0)
            _bf16("mtp_layers.0.attention.indexer.q_input_norm.bias", (h,), seed=0.0)
            _bf16("mtp_layers.0.attention.indexer.k_norm.weight", (idx_dim,), seed=1.0)
            _bf16("mtp_layers.0.attention.indexer.k_norm.bias", (idx_dim,), seed=0.0)
            _bf16("mtp_layers.0.shortcut_moe_pre_norm.weight", (h,), seed=1.0)
            _bf16("mtp_layers.0.gate.weight", (n_experts, h))
            _f32("mtp_layers.0.router_biases", (n_experts,))
            _bf16("mtp_layers.0.routed_expert_down_proj.weight", (latent, h))
            _bf16("mtp_layers.0.routed_expert_norm.weight", (latent,), seed=1.0)
            _bf16("mtp_layers.0.routed_expert_up_proj.weight", (h, latent))
            _bf16_qs("mtp_layers.0.shared_experts.w1.weight", (inter, h))
            _bf16_qs("mtp_layers.0.shared_experts.w2.weight", (h, inter))
            _experts("mtp_layers.0", "language_model.mtp.layers.0.mlp")

            # Pixtral vision encoder with distinct row tags on wq/wk to verify NeoX RoPE permutation
            _bf16("vision_encoder.patch_conv.weight", (v_hidden, 3, 14, 14))
            _bf16("vision_encoder.ln_pre.weight", (v_hidden,), seed=1.0)
            _bf16("vision_encoder.transformer.layers.0.attention_norm.weight", (v_hidden,), seed=0.05)
            wq_rows = [_bf16_bytes([float(r)] * v_hidden) for r in range(v_hidden)]
            wk_rows = [_bf16_bytes([float(r) + 100.0] * v_hidden) for r in range(v_hidden)]
            wv_rows = [_bf16_bytes([float(r) + 200.0] * v_hidden) for r in range(v_hidden)]
            tensors["vision_encoder.transformer.layers.0.attention.wq.weight"] = (
                "BF16",
                (v_hidden, v_hidden),
                b"".join(wq_rows),
            )
            tensors["vision_encoder.transformer.layers.0.attention.wk.weight"] = (
                "BF16",
                (v_hidden, v_hidden),
                b"".join(wk_rows),
            )
            tensors["vision_encoder.transformer.layers.0.attention.wv.weight"] = (
                "BF16",
                (v_hidden, v_hidden),
                b"".join(wv_rows),
            )
            _bf16("vision_encoder.transformer.layers.0.attention.wo.weight", (v_hidden, v_hidden))
            _bf16("vision_encoder.transformer.layers.0.ffn_norm.weight", (v_hidden,), seed=1.0)
            _bf16("vision_encoder.transformer.layers.0.feed_forward.w1.weight", (v_inter, v_hidden))
            _bf16("vision_encoder.transformer.layers.0.feed_forward.w3.weight", (v_inter, v_hidden))
            _bf16("vision_encoder.transformer.layers.0.feed_forward.w2.weight", (v_hidden, v_inter))
            _bf16("pre_mm_projector_norm.weight", (v_hidden,), seed=1.0)
            _bf16("patch_merger.merging_layer.weight", (v_hidden, v_hidden * 4))
            _bf16("vision_language_adapter.w_in.weight", (h, v_hidden))
            _bf16("vision_language_adapter.w_out.weight", (h, h))

            shard_name = "consolidated-00001-of-00001.safetensors"
            _write_safetensors(src / shard_name, tensors)
            (src / "consolidated.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "metadata": {"total_size": sum(len(v[2]) for v in tensors.values())},
                        "weight_map": {k: shard_name for k in sorted(tensors)},
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            out = tmp_path / "out_upstream"
            convert_model(src, out, preset="q4-dynamic", quantize_backend="stdlib")
            self.assertEqual(validate_output(out), ())

            # Verify synthesized config values from real upstream params.json
            cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
            tc = cfg["text_config"]
            self.assertEqual(tc["num_residual_streams"], 3)
            self.assertEqual(tc["wide_residual_max_forget"], 0.1)
            self.assertEqual(tc["routed_scaling_factor"], 3.16)
            self.assertEqual(tc["moe_latent_size"], latent)
            self.assertEqual(tc["scoring_func"], "sigmoid")
            self.assertTrue(tc["norm_topk_prob"])
            self.assertEqual(tc["activation_tanh_clamp_scale"], 16.0)
            self.assertIsNone(tc["linear_decay_lower_bound"])
            self.assertEqual(cfg["image_token_index"], 10)
            self.assertEqual(cfg["vision_config"]["head_dim"], v_head_dim)

            # Verify 2D conv1d -> 3D MLX [C, K, 1]
            st_idx = json.loads((out / "model.safetensors.index.json").read_text(encoding="utf-8"))
            wmap = st_idx["weight_map"]
            conv_key = "language_model.model.layers.0.self_attn.conv1d.weight"
            conv_hdr = read_header(out / wmap[conv_key])
            self.assertEqual(conv_hdr.entry(conv_key).shape, (q_ch + k_ch + v_ch, conv_k, 1))

            # Verify lossless MXFP4 byte-for-byte passthrough from `weight_scale`
            for m_base in (
                "language_model.model.layers.2.mlp.switch_mlp.w1",
                "language_model.model.layers.2.mlp.switch_mlp.w2",
                "language_model.mtp.layers.0.mlp.switch_mlp.w1",
                "language_model.mtp.layers.0.mlp.switch_mlp.w2",
            ):
                sp = out / wmap[f"{m_base}.weight"]
                sh = read_header(sp)
                self.assertEqual(
                    read_payload(sp, sh, sh.entry(f"{m_base}.weight")),
                    expected_mxfp4[f"{m_base}.weight"],
                )
                self.assertEqual(
                    read_payload(sp, sh, sh.entry(f"{m_base}.scales")),
                    expected_mxfp4[f"{m_base}.scales"],
                )

            # Verify Pixtral wq/wk NeoX RoPE row permutation (and v_proj unpermuted)
            row_bytes = v_hidden * 2
            half = v_head_dim // 2
            expected_perm = [
                h_idx * v_head_dim + (2 * j if pos < half else 2 * (pos - half) + 1)
                for h_idx in range(v_heads)
                for pos, j in ((p, p % half) for p in range(v_head_dim))
            ]
            for canon_proj, orig_rows, should_permute in (
                ("vision_tower.transformer.layers.0.attention.q_proj.weight", wq_rows, True),
                ("vision_tower.transformer.layers.0.attention.k_proj.weight", wk_rows, True),
                ("vision_tower.transformer.layers.0.attention.v_proj.weight", wv_rows, False),
            ):
                sp = out / wmap[canon_proj]
                sh = read_header(sp)
                raw = read_payload(sp, sh, sh.entry(canon_proj))
                got_rows = [raw[i * row_bytes : (i + 1) * row_bytes] for i in range(v_hidden)]
                expected_rows = (
                    [orig_rows[idx] for idx in expected_perm] if should_permute else orig_rows
                )
                self.assertEqual(got_rows, expected_rows, f"mismatch on {canon_proj}")

            # Negative control: adding an unmapped Megatron tensor MUST fail closed
            tensors["layers.0.unexpected_mystery_tensor.weight"] = ("BF16", (4,), _bf16_bytes([1.0] * 4))
            _write_safetensors(src / shard_name, tensors)
            (src / "consolidated.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "metadata": {"total_size": sum(len(v[2]) for v in tensors.values())},
                        "weight_map": {k: shard_name for k in sorted(tensors)},
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            with self.assertRaises(DriveError) as ctx:
                convert_model(src, tmp_path / "out_unmapped", preset="q4-dynamic", quantize_backend="stdlib")
            self.assertIn("unmapped", str(ctx.exception))

            # Negative control: orphan `.qscale_weight` with no companion weight MUST fail closed.
            del tensors["layers.0.unexpected_mystery_tensor.weight"]
            tensors["layers.0.orphan_module.qscale_weight"] = ("F32", (1,), _f32_bytes([0.125]))
            _write_safetensors(src / shard_name, tensors)
            (src / "consolidated.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "metadata": {"total_size": sum(len(v[2]) for v in tensors.values())},
                        "weight_map": {k: shard_name for k in sorted(tensors)},
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            with self.assertRaises(DriveError) as ctx_qs:
                convert_model(src, tmp_path / "out_orphan_qscale", preset="q4-dynamic", quantize_backend="stdlib")
            self.assertIn("unmapped", str(ctx_qs.exception))

    def test_fp8_qscale_rounding_stdlib_numpy_bit_exact_and_malformed_json_error(self) -> None:
        from convert.convert.models.mistral_large5 import (
            MistralLarge5ConvertError,
            postprocess_mistral_large5_runtime_files,
        )

        # Include exact E4M3 midpoint quotients, non-power-of-two scales, and NaN payload.
        bf16_u16 = [0x3F80 + (i % 17) * 7 for i in range(32)]
        bf16_u16[0] = 0x7FC5  # non-canonical NaN payload -> must canonicalize to 0x7FC0
        bf16_payload = struct.pack("<32H", *bf16_u16)
        qscale_payload = struct.pack("<1f", 0.3)
        got_stdlib = apply_fp8_qscale_rounding_bf16(
            bf16_payload, qscale_payload, (1, 32), backend="stdlib"
        )
        self.assertEqual(struct.unpack("<H", got_stdlib[:2])[0], 0x7FC0)
        try:
            import numpy as _np  # noqa: F401
        except ImportError:
            pass
        else:
            got_numpy = apply_fp8_qscale_rounding_bf16(
                bf16_payload, qscale_payload, (1, 32), backend="numpy"
            )
            self.assertEqual(got_stdlib, got_numpy)

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            out = Path(tmp) / "out"
            src.mkdir()
            out.mkdir()
            (out / "config.json").write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(MistralLarge5ConvertError):
                postprocess_mistral_large5_runtime_files(src, out, ("config.json",))


if __name__ == "__main__":
    unittest.main()
