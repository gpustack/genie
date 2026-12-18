"""Offline unit tests for `clover_moe` conversion, MLX sanitization, validator, and model card.

Exercises:
- `load_config` acceptance/refusal for `CloverMoeModelLM` (`clover_moe`)
- `manifest_clover.toml` parsing, mutual disjointness, and auto-selection
- Dynamic presets (`q4-dynamic`, `q5-dynamic`, `q6-dynamic`, `q8-dynamic`) and
  `--preserve-sensitive` (`gates`, `sensitive`, `trunk`, `non-expert`) + `--rule`
- Full multi-shard synthetic HF BF16/F32 conversion:
  - 64B-header-padded / 16B-weight-aligned safetensors output
  - Split-halves `experts.gate_up_proj` (`[E, 2*I, H]` -> `switch_mlp.gate_proj`
    rows `[0..I]` and `switch_mlp.up_proj` rows `[I..2*I]`) and `experts.down_proj`
    -> `switch_mlp.down_proj`
  - Preservation in full precision (`BF16`/`F32`) of `conv_right_weight`,
    `bd_softmax_logit_scale`, `bd_softmax_history_bias`, `bd_softmax_history_c`,
    `conv1d.weight`, `A_log`, `dt_bias`, `in_proj_a`, `in_proj_b`, `mlp.gate`,
    `mlp.shared_expert_gate`, and all RMSNorm weights
  - `+1.0` fold on zero-centered backbone norms (`input_layernorm`,
    `post_attention_layernorm`, `q_norm`, `k_norm`, `model.norm`) while NEVER
    double-shifting one-centered `linear_attn.norm.weight`
  - No double `+1.0` fold when source is already pre-sanitized MLX layout
  - `generation_config.json`, `chat_template.jinja`, `tokenizer.json` preservation
- Validator positive (`0` findings) & negative controls (missing/quantized `BD-GDN`
  tensors, unsanitized/double-shifted RMSNorms, leaked HF tensors, corrupt runtime files)
- Portable Clover model card (`base_model: Diffuspace/Clover-35B-A3B-Preview`,
  `base_model_relation: quantized`, `license: apache-2.0`, zero local paths/secrets).
"""

import json
import struct
import tempfile
import unittest
from pathlib import Path

from convert.convert.classify import classify_keys
from convert.convert.drive import DriveError, convert_model
from convert.convert.layout import ALIGNMENT, PAD_PREFIX, WEIGHT_ALIGNMENT
from convert.convert.manifest import (
    CLOVER_MANIFEST_PATH,
    CLOVER_MODEL_TYPE,
    default_manifest_path_for_config,
    load as load_manifest,
    resolve_precision_plan,
    validate_against_keys,
)
from convert.convert.models.clover import (
    CLOVER_ARCHITECTURE,
    CLOVER_CRATE_PATH,
    CLOVER_SOURCE_REPO,
    is_clover_config,
)
from convert.convert.profile import ConfigError, load_config
from convert.convert.quantize import dequantize_block_stdlib, f32_to_bf16_u16
from convert.convert.reader import read_header, read_payload
from convert.convert.upload import render_model_card
from convert.convert.validate import SAFETENSORS_INDEX_NAME, validate_output

from .test_mixed_precision import _bf16_payload, _write_safetensors
from .test_validate import _write_raw_shard


def _bf16_bytes_from_f32(values: list[float]) -> bytes:
    return struct.pack(f"<{len(values)}H", *(f32_to_bf16_u16(v) for v in values))


def _bf16_bytes_to_f32(raw: bytes) -> list[float]:
    u16s = struct.unpack(f"<{len(raw) // 2}H", raw)
    return [struct.unpack("<f", struct.pack("<I", u << 16))[0] for u in u16s]


def _f32_bytes(values: list[float]) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def _f32_from_bytes(raw: bytes) -> list[float]:
    return list(struct.unpack(f"<{len(raw) // 4}f", raw))


def _build_mini_clover_checkpoint(
    root: Path,
    *,
    already_mlx_layout: bool = False,
    f32_bd_scalars: bool = True,
    include_readme: bool = True,
) -> tuple[Path, dict[str, list[float]]]:
    """Build a synthetic multi-shard Clover MoE checkpoint (1 linear + 1 full layer)."""
    root.mkdir(parents=True, exist_ok=True)

    hidden = 64
    num_experts = 4
    moe_inter = 64
    shared_inter = 64
    linear_kh = 4
    linear_kd = 16
    linear_vh = 8
    linear_vd = 16
    conv_channels = 2 * linear_kh * linear_kd + linear_vh * linear_vd  # 128 + 128 = 256
    conv_k = 4
    vocab_size = 64
    head_dim = 32
    num_attn_heads = 4
    num_kv_heads = 2

    config = {
        "architectures": [CLOVER_ARCHITECTURE],
        "model_type": CLOVER_MODEL_TYPE,
        "attention_bias": False,
        "attn_output_gate": True,
        "block_size": 32,
        "bos_token_id": 1,
        "dtype": "bfloat16",
        "eos_token_id": 2,
        "full_attention_interval": 2,
        "head_dim": head_dim,
        "hidden_act": "silu",
        "hidden_size": hidden,
        "layer_types": ["linear_attention", "full_attention"],
        "linear_conv_kernel_dim": conv_k,
        "linear_key_head_dim": linear_kd,
        "linear_num_key_heads": linear_kh,
        "linear_num_value_heads": linear_vh,
        "linear_value_head_dim": linear_vd,
        "mamba_ssm_dtype": "float32",
        "mask_token_id": 3,
        "max_position_embeddings": 4096,
        "moe_block_coreset_enabled": True,
        "moe_block_coreset_top_p": 0.9,
        "moe_intermediate_size": moe_inter,
        "num_attention_heads": num_attn_heads,
        "num_experts": num_experts,
        "num_experts_per_tok": 2,
        "num_hidden_layers": 2,
        "num_key_value_heads": num_kv_heads,
        "num_shared_experts": 1,
        "partial_rotary_factor": 0.25,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000,
            "rope_type": "default",
        },
        "shared_expert_intermediate_size": shared_inter,
        "tie_word_embeddings": False,
        "use_cache": True,
        "vocab_size": vocab_size,
        "denoising_config": {"algorithm": "low_confidence", "threshold": 0.95},
    }
    (root / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (root / "generation_config.json").write_text(
        json.dumps(
            {
                "max_new_tokens": 2048,
                "do_sample": False,
                "use_cache": True,
                "eos_token_id": [2, 1],
                "pad_token_id": 1,
                "bos_token_id": 1,
                "presence_penalty": 0.9,
                "frequency_penalty": 0.0,
                "repetition_penalty": 1.05,
                "dllm_length_penalty": 10.0,
                "dllm_length_penalty_start": 512,
                "dllm_length_penalty_window": 512,
                "dllm_think_end_bias": 10.0,
                "dllm_think_end_start": 256,
                "dllm_think_end_window": 256,
                "dllm_think_end_token_id": 4,
                "temperature": 1.0,
                "top_p": 1.0,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (root / "tokenizer.json").write_text(
        json.dumps(
            {
                "version": "1.0",
                "added_tokens": [],
                "model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": []},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (root / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "Qwen2Tokenizer", "mask_token": "<|mask|>"}, indent=2),
        encoding="utf-8",
    )
    (root / "chat_template.jinja").write_text(
        "{%- for m in messages %}{{ m.role }}: {{ m.content }}{% endfor %}",
        encoding="utf-8",
    )
    if include_readme:
        (root / "README.md").write_text(
            "---\nlicense: apache-2.0\n---\n# Clover\n",
            encoding="utf-8",
        )

    shard1: list[tuple[str, str, tuple[int, ...], bytes]] = []
    shard2: list[tuple[str, str, tuple[int, ...], bytes]] = []
    truth: dict[str, list[float]] = {}

    shard1.append(
        ("model.embed_tokens.weight", "BF16", (vocab_size, hidden), _bf16_payload(vocab_size * hidden, 1))
    )
    shard2.append(
        ("lm_head.weight", "BF16", (vocab_size, hidden), _bf16_payload(vocab_size * hidden, 2))
    )

    norm_offset = 1.0 if already_mlx_layout else 0.0
    final_norm_vals = [norm_offset + 0.05 * ((i % 5) - 2) for i in range(hidden)]
    final_norm_raw = _bf16_bytes_from_f32(final_norm_vals)
    truth["model.norm.weight"] = _bf16_bytes_to_f32(final_norm_raw)
    shard2.append(("model.norm.weight", "BF16", (hidden,), final_norm_raw))

    for layer_idx, kind in enumerate(config["layer_types"]):
        lp = f"model.layers.{layer_idx}"
        target_norm_shard = shard1 if layer_idx == 0 else shard2

        for ln in ("input_layernorm.weight", "post_attention_layernorm.weight"):
            vals = [norm_offset + 0.03 * ((i + layer_idx) % 7 - 3) for i in range(hidden)]
            raw = _bf16_bytes_from_f32(vals)
            truth[f"{lp}.{ln}"] = _bf16_bytes_to_f32(raw)
            target_norm_shard.append((f"{lp}.{ln}", "BF16", (hidden,), raw))

        if kind == "linear_attention":
            conv_shape = (conv_channels, conv_k, 1) if already_mlx_layout else (conv_channels, 1, conv_k)
            conv_raw = _bf16_payload(conv_channels * conv_k, 10 + layer_idx)
            truth[f"{lp}.linear_attn.conv1d.weight"] = _bf16_bytes_to_f32(conv_raw)
            shard1.append((f"{lp}.linear_attn.conv1d.weight", "BF16", conv_shape, conv_raw))

            conv_right_raw = _bf16_payload(conv_channels * (conv_k - 1), 11 + layer_idx)
            truth[f"{lp}.linear_attn.conv_right_weight"] = _bf16_bytes_to_f32(conv_right_raw)
            shard1.append(
                (f"{lp}.linear_attn.conv_right_weight", "BF16", (conv_channels, 1, conv_k - 1), conv_right_raw)
            )

            scalar_dtype = "F32" if f32_bd_scalars else "BF16"
            for sname, base_val in (
                ("bd_softmax_logit_scale", 10.0),
                ("bd_softmax_history_bias", 5.0),
                ("bd_softmax_history_c", 1.0),
            ):
                svals = [base_val + 0.05 * i for i in range(linear_vh)]
                sraw = _f32_bytes(svals) if f32_bd_scalars else _bf16_bytes_from_f32(svals)
                truth[f"{lp}.linear_attn.{sname}"] = (
                    _f32_from_bytes(sraw) if f32_bd_scalars else _bf16_bytes_to_f32(sraw)
                )
                shard1.append((f"{lp}.linear_attn.{sname}", scalar_dtype, (linear_vh,), sraw))

            alog_raw = _bf16_payload(linear_vh, 12)
            dt_raw = _bf16_payload(linear_vh, 13)
            truth[f"{lp}.linear_attn.A_log"] = _bf16_bytes_to_f32(alog_raw)
            truth[f"{lp}.linear_attn.dt_bias"] = _bf16_bytes_to_f32(dt_raw)
            shard1.append((f"{lp}.linear_attn.A_log", "BF16", (linear_vh,), alog_raw))
            shard1.append((f"{lp}.linear_attn.dt_bias", "BF16", (linear_vh,), dt_raw))

            # linear_attn.norm.weight is ALWAYS one-centered and MUST NEVER receive +1.0!
            gdn_norm_vals = [0.95 + 0.01 * (i % 5) for i in range(linear_vd)]
            gdn_norm_raw = _bf16_bytes_from_f32(gdn_norm_vals)
            truth[f"{lp}.linear_attn.norm.weight"] = _bf16_bytes_to_f32(gdn_norm_raw)
            shard1.append((f"{lp}.linear_attn.norm.weight", "BF16", (linear_vd,), gdn_norm_raw))

            in_a_raw = _bf16_payload(linear_vh * hidden, 14)
            in_b_raw = _bf16_payload(linear_vh * hidden, 15)
            truth[f"{lp}.linear_attn.in_proj_a.weight"] = _bf16_bytes_to_f32(in_a_raw)
            truth[f"{lp}.linear_attn.in_proj_b.weight"] = _bf16_bytes_to_f32(in_b_raw)
            shard1.append((f"{lp}.linear_attn.in_proj_a.weight", "BF16", (linear_vh, hidden), in_a_raw))
            shard1.append((f"{lp}.linear_attn.in_proj_b.weight", "BF16", (linear_vh, hidden), in_b_raw))

            shard1.append(
                (f"{lp}.linear_attn.in_proj_qkv.weight", "BF16", (conv_channels, hidden), _bf16_payload(conv_channels * hidden, 16))
            )
            shard1.append(
                (f"{lp}.linear_attn.in_proj_z.weight", "BF16", (linear_vh * linear_vd, hidden), _bf16_payload(linear_vh * linear_vd * hidden, 17))
            )
            shard1.append(
                (f"{lp}.linear_attn.out_proj.weight", "BF16", (hidden, linear_vh * linear_vd), _bf16_payload(hidden * linear_vh * linear_vd, 18))
            )
        else:
            for qk in ("self_attn.q_norm.weight", "self_attn.k_norm.weight"):
                vals = [norm_offset + 0.04 * ((i % 9) - 4) for i in range(head_dim)]
                raw = _bf16_bytes_from_f32(vals)
                truth[f"{lp}.{qk}"] = _bf16_bytes_to_f32(raw)
                shard2.append((f"{lp}.{qk}", "BF16", (head_dim,), raw))
            shard2.append(
                (f"{lp}.self_attn.q_proj.weight", "BF16", (num_attn_heads * head_dim * 2, hidden), _bf16_payload(num_attn_heads * head_dim * 2 * hidden, 20))
            )
            shard2.append(
                (f"{lp}.self_attn.k_proj.weight", "BF16", (num_kv_heads * head_dim, hidden), _bf16_payload(num_kv_heads * head_dim * hidden, 21))
            )
            shard2.append(
                (f"{lp}.self_attn.v_proj.weight", "BF16", (num_kv_heads * head_dim, hidden), _bf16_payload(num_kv_heads * head_dim * hidden, 22))
            )
            shard2.append(
                (f"{lp}.self_attn.o_proj.weight", "BF16", (hidden, num_attn_heads * head_dim), _bf16_payload(hidden * num_attn_heads * head_dim, 23))
            )

        # MoE router + shared expert + routed experts.
        exp_shard = shard1 if layer_idx == 0 else shard2
        router_raw = _bf16_payload(num_experts * hidden, 30 + layer_idx)
        sgate_raw = _bf16_payload(hidden, 31 + layer_idx)
        truth[f"{lp}.mlp.gate.weight"] = _bf16_bytes_to_f32(router_raw)
        truth[f"{lp}.mlp.shared_expert_gate.weight"] = _bf16_bytes_to_f32(sgate_raw)
        exp_shard.append((f"{lp}.mlp.gate.weight", "BF16", (num_experts, hidden), router_raw))
        exp_shard.append((f"{lp}.mlp.shared_expert_gate.weight", "BF16", (1, hidden), sgate_raw))
        exp_shard.append(
            (f"{lp}.mlp.shared_expert.gate_proj.weight", "BF16", (shared_inter, hidden), _bf16_payload(shared_inter * hidden, 32 + layer_idx))
        )
        exp_shard.append(
            (f"{lp}.mlp.shared_expert.up_proj.weight", "BF16", (shared_inter, hidden), _bf16_payload(shared_inter * hidden, 33 + layer_idx))
        )
        exp_shard.append(
            (f"{lp}.mlp.shared_expert.down_proj.weight", "BF16", (hidden, shared_inter), _bf16_payload(hidden * shared_inter, 34 + layer_idx))
        )

        gate_truth: list[float] = []
        up_truth: list[float] = []
        gate_up_raw = bytearray()
        for e in range(num_experts):
            g_vals = [((e + 1) * 0.2 + ((i % 15) - 7) * 0.04) for i in range(moe_inter * hidden)]
            u_vals = [(-(e + 1) * 0.15 + ((i % 13) - 6) * 0.05) for i in range(moe_inter * hidden)]
            g_raw = _bf16_bytes_from_f32(g_vals)
            u_raw = _bf16_bytes_from_f32(u_vals)
            gate_truth.extend(_bf16_bytes_to_f32(g_raw))
            up_truth.extend(_bf16_bytes_to_f32(u_raw))
            gate_up_raw.extend(g_raw)
            gate_up_raw.extend(u_raw)
        down_raw = _bf16_payload(num_experts * hidden * moe_inter, 40 + layer_idx)
        truth[f"{lp}.mlp.switch_mlp.gate_proj.weight"] = gate_truth
        truth[f"{lp}.mlp.switch_mlp.up_proj.weight"] = up_truth
        truth[f"{lp}.mlp.switch_mlp.down_proj.weight"] = _bf16_bytes_to_f32(down_raw)

        if already_mlx_layout:
            exp_shard.append(
                (f"{lp}.mlp.switch_mlp.gate_proj.weight", "BF16", (num_experts, moe_inter, hidden), _bf16_bytes_from_f32(gate_truth))
            )
            exp_shard.append(
                (f"{lp}.mlp.switch_mlp.up_proj.weight", "BF16", (num_experts, moe_inter, hidden), _bf16_bytes_from_f32(up_truth))
            )
            exp_shard.append(
                (f"{lp}.mlp.switch_mlp.down_proj.weight", "BF16", (num_experts, hidden, moe_inter), down_raw)
            )
        else:
            exp_shard.append(
                (f"{lp}.mlp.experts.gate_up_proj", "BF16", (num_experts, 2 * moe_inter, hidden), bytes(gate_up_raw))
            )
            exp_shard.append(
                (f"{lp}.mlp.experts.down_proj", "BF16", (num_experts, hidden, moe_inter), down_raw)
            )

    s1, s2 = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
    _write_safetensors(root / s1, shard1)
    _write_safetensors(root / s2, shard2)
    wmap = {k: s1 for k, _, _, _ in shard1}
    wmap.update({k: s2 for k, _, _, _ in shard2})
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": wmap}, indent=2), encoding="utf-8"
    )
    return root, truth


class CloverConverterTest(unittest.TestCase):
    def test_config_gate_and_manifest_presets(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src, _ = _build_mini_clover_checkpoint(tmp_path / "src")
            cfg = load_config(src / "config.json")
            self.assertTrue(is_clover_config(cfg))
            self.assertEqual(default_manifest_path_for_config(cfg), CLOVER_MANIFEST_PATH)

            # Negative controls on invalid Clover configs.
            for label, mutator in (
                ("wrong_model_type", lambda c: c.update({"model_type": "qwen4_moe"})),
                ("missing_num_experts", lambda c: c.pop("num_experts")),
                ("bad_hidden_act", lambda c: c.update({"hidden_act": "gelu"})),
                ("disabled_attn_gate", lambda c: c.update({"attn_output_gate": False})),
                ("bad_top_p", lambda c: c.update({"moe_block_coreset_top_p": 1.5})),
                ("bad_conv_dim", lambda c: c.update({"linear_conv_kernel_dim": 1})),
                ("bad_experts_per_tok", lambda c: c.update({"num_experts_per_tok": 999})),
            ):
                with self.subTest(case=label):
                    bad = json.loads((src / "config.json").read_text(encoding="utf-8"))
                    mutator(bad)
                    bad_path = tmp_path / f"bad_{label}.json"
                    bad_path.write_text(json.dumps(bad), encoding="utf-8")
                    with self.assertRaises(ConfigError):
                        load_config(bad_path)

        manifest = load_manifest(CLOVER_MANIFEST_PATH)
        self.assertEqual(manifest.model_type, CLOVER_MODEL_TYPE)
        sample_keys = (
            "model.embed_tokens.weight",
            "lm_head.weight",
            "model.norm.weight",
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.post_attention_layernorm.weight",
            "model.layers.0.linear_attn.conv1d.weight",
            "model.layers.0.linear_attn.conv_right_weight",
            "model.layers.0.linear_attn.A_log",
            "model.layers.0.linear_attn.dt_bias",
            "model.layers.0.linear_attn.bd_softmax_logit_scale",
            "model.layers.0.linear_attn.bd_softmax_history_bias",
            "model.layers.0.linear_attn.bd_softmax_history_c",
            "model.layers.0.linear_attn.in_proj_a.weight",
            "model.layers.0.linear_attn.in_proj_b.weight",
            "model.layers.0.linear_attn.in_proj_qkv.weight",
            "model.layers.0.linear_attn.in_proj_z.weight",
            "model.layers.0.linear_attn.norm.weight",
            "model.layers.0.linear_attn.out_proj.weight",
            "model.layers.0.mlp.gate.weight",
            "model.layers.0.mlp.shared_expert_gate.weight",
            "model.layers.0.mlp.shared_expert.gate_proj.weight",
            "model.layers.0.mlp.shared_expert.up_proj.weight",
            "model.layers.0.mlp.shared_expert.down_proj.weight",
            "model.layers.0.mlp.switch_mlp.gate_proj.weight",
            "model.layers.0.mlp.switch_mlp.up_proj.weight",
            "model.layers.0.mlp.switch_mlp.down_proj.weight",
            "model.layers.1.self_attn.q_proj.weight",
            "model.layers.1.self_attn.k_proj.weight",
            "model.layers.1.self_attn.v_proj.weight",
            "model.layers.1.self_attn.o_proj.weight",
            "model.layers.1.self_attn.q_norm.weight",
            "model.layers.1.self_attn.k_norm.weight",
        )
        validate_against_keys(manifest, sample_keys)
        cls = classify_keys(sample_keys, manifest)

        # Sensitive BD-GDN, GDN gates, routers, shared-expert gates, and norms are ALWAYS preserved.
        always_preserved = {
            "model.norm.weight",
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.post_attention_layernorm.weight",
            "model.layers.0.linear_attn.conv1d.weight",
            "model.layers.0.linear_attn.conv_right_weight",
            "model.layers.0.linear_attn.A_log",
            "model.layers.0.linear_attn.dt_bias",
            "model.layers.0.linear_attn.bd_softmax_logit_scale",
            "model.layers.0.linear_attn.bd_softmax_history_bias",
            "model.layers.0.linear_attn.bd_softmax_history_c",
            "model.layers.0.linear_attn.in_proj_a.weight",
            "model.layers.0.linear_attn.in_proj_b.weight",
            "model.layers.0.linear_attn.norm.weight",
            "model.layers.0.mlp.gate.weight",
            "model.layers.0.mlp.shared_expert_gate.weight",
            "model.layers.1.self_attn.q_norm.weight",
            "model.layers.1.self_attn.k_norm.weight",
        }
        self.assertEqual(set(cls.preserved), always_preserved)

        p4 = resolve_precision_plan(cls, manifest, preset="q4-dynamic")
        self.assertEqual(p4.base_bits, 4)
        self.assertEqual(p4.bits_by_key["model.layers.0.mlp.switch_mlp.gate_proj.weight"], 4)
        self.assertEqual(p4.bits_by_key["model.layers.0.linear_attn.in_proj_qkv.weight"], 6)
        self.assertEqual(p4.bits_by_key["model.layers.0.mlp.shared_expert.gate_proj.weight"], 6)
        self.assertEqual(p4.bits_by_key["model.layers.1.self_attn.q_proj.weight"], 6)
        self.assertEqual(p4.bits_by_key["model.embed_tokens.weight"], 8)
        self.assertEqual(p4.bits_by_key["lm_head.weight"], 8)

        p5 = resolve_precision_plan(cls, manifest, preset="q5-dynamic")
        self.assertEqual(p5.base_bits, 5)
        self.assertEqual(p5.bits_by_key["model.layers.0.mlp.switch_mlp.gate_proj.weight"], 5)
        self.assertEqual(p5.bits_by_key["model.layers.0.linear_attn.in_proj_qkv.weight"], 8)
        self.assertEqual(p5.bits_by_key["model.layers.1.self_attn.q_proj.weight"], 8)

        p6 = resolve_precision_plan(cls, manifest, preset="q6-dynamic")
        self.assertEqual(p6.base_bits, 6)
        self.assertEqual(p6.bits_by_key["model.layers.0.mlp.switch_mlp.gate_proj.weight"], 6)
        self.assertEqual(p6.bits_by_key["model.layers.1.self_attn.q_proj.weight"], 8)

        p8 = resolve_precision_plan(cls, manifest, preset="q8-dynamic")
        self.assertEqual(p8.base_bits, 8)
        self.assertEqual(p8.bits_by_key["model.layers.0.mlp.switch_mlp.gate_proj.weight"], 8)
        self.assertIs(p8.overrides["model.embed_tokens"], False)
        self.assertIs(p8.overrides["lm_head"], False)

        # --preserve-sensitive tiers + --rule precedence.
        for tier, expect_bf16 in (
            ("gates", {"model.embed_tokens"}),
            ("sensitive", {"model.embed_tokens", "lm_head"}),
            (
                "trunk",
                {
                    "model.embed_tokens",
                    "model.layers.0.linear_attn.in_proj_qkv",
                    "model.layers.0.linear_attn.in_proj_z",
                    "model.layers.0.linear_attn.out_proj",
                    "model.layers.0.mlp.shared_expert.gate_proj",
                    "model.layers.0.mlp.shared_expert.up_proj",
                    "model.layers.0.mlp.shared_expert.down_proj",
                    "model.layers.1.self_attn.q_proj",
                    "model.layers.1.self_attn.k_proj",
                    "model.layers.1.self_attn.v_proj",
                    "model.layers.1.self_attn.o_proj",
                },
            ),
            (
                "non-expert",
                {
                    "model.embed_tokens",
                    "lm_head",
                    "model.layers.0.linear_attn.in_proj_qkv",
                    "model.layers.0.linear_attn.in_proj_z",
                    "model.layers.0.linear_attn.out_proj",
                    "model.layers.0.mlp.shared_expert.gate_proj",
                    "model.layers.0.mlp.shared_expert.up_proj",
                    "model.layers.0.mlp.shared_expert.down_proj",
                    "model.layers.1.self_attn.q_proj",
                    "model.layers.1.self_attn.k_proj",
                    "model.layers.1.self_attn.v_proj",
                    "model.layers.1.self_attn.o_proj",
                },
            ),
        ):
            with self.subTest(tier=tier):
                plan = resolve_precision_plan(
                    cls, manifest, preset="q4-dynamic", preserve_sensitive=tier
                )
                bf16_mods = {k for k, v in plan.overrides.items() if v is False}
                self.assertEqual(bf16_mods, expect_bf16)
                self.assertEqual(
                    plan.bits_by_key["model.layers.0.mlp.switch_mlp.gate_proj.weight"], 4
                )

        # User --rule overrides --preserve-sensitive.
        prec = resolve_precision_plan(
            cls,
            manifest,
            preset="q4-dynamic",
            preserve_sensitive="non-expert",
            rules=("lm_head.weight:8",),
        )
        self.assertEqual(prec.bits_by_key["lm_head.weight"], 8)

    def test_convert_clover_across_dynamic_presets_split_halves_norms_and_bd_gdn(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src, truth = _build_mini_clover_checkpoint(tmp_path / "src_hf")

            for preset, base_bits in (
                ("q4-dynamic", 4),
                ("q5-dynamic", 5),
                ("q6-dynamic", 6),
                ("q8-dynamic", 8),
            ):
                with self.subTest(preset=preset):
                    out = tmp_path / f"out_{preset}"
                    summary = convert_model(
                        src, out, preset=preset, quantize_backend="stdlib"
                    )
                    self.assertEqual(summary["quantization"]["bits"], base_bits)

                    findings = validate_output(out)
                    self.assertEqual(
                        findings, (), f"{preset} findings: {[str(f) for f in findings]}"
                    )

                    st_idx = json.loads(
                        (out / SAFETENSORS_INDEX_NAME).read_text(encoding="utf-8")
                    )
                    wmap = st_idx["weight_map"]
                    self.assertFalse(any(k.startswith(PAD_PREFIX) for k in wmap))
                    self.assertFalse(any(".mlp.experts." in k for k in wmap))

                    # Alignment check.
                    for shard_name in sorted(set(wmap.values())):
                        hdr = read_header(out / shard_name)
                        self.assertEqual(hdr.data_start % ALIGNMENT, 0)
                        for entry in hdr.entries:
                            if entry.dtype == "U32" and len(entry.shape) >= 2:
                                self.assertEqual(
                                    (hdr.data_start + entry.relative_start) % WEIGHT_ALIGNMENT,
                                    0,
                                )

                    # Verify BD-GDN and sensitive tensors stayed unquantized & bit-exact.
                    for exact_bf16_key in (
                        "model.layers.0.linear_attn.conv_right_weight",
                        "model.layers.0.linear_attn.A_log",
                        "model.layers.0.linear_attn.dt_bias",
                        "model.layers.0.linear_attn.in_proj_a.weight",
                        "model.layers.0.linear_attn.in_proj_b.weight",
                        "model.layers.0.linear_attn.norm.weight",
                        "model.layers.0.mlp.gate.weight",
                        "model.layers.0.mlp.shared_expert_gate.weight",
                    ):
                        sh = out / wmap[exact_bf16_key]
                        hdr = read_header(sh)
                        ent = hdr.entry(exact_bf16_key)
                        self.assertEqual(ent.dtype, "BF16")
                        self.assertEqual(
                            _bf16_bytes_to_f32(read_payload(sh, hdr, ent)),
                            truth[exact_bf16_key],
                            f"{exact_bf16_key} altered",
                        )

                    conv_r_entry = read_header(out / wmap["model.layers.0.linear_attn.conv_right_weight"]).entry(
                        "model.layers.0.linear_attn.conv_right_weight"
                    )
                    self.assertEqual(conv_r_entry.shape, (256, 1, 3))

                    for scalar_key in (
                        "model.layers.0.linear_attn.bd_softmax_logit_scale",
                        "model.layers.0.linear_attn.bd_softmax_history_bias",
                        "model.layers.0.linear_attn.bd_softmax_history_c",
                    ):
                        sh = out / wmap[scalar_key]
                        hdr = read_header(sh)
                        ent = hdr.entry(scalar_key)
                        self.assertEqual(ent.dtype, "F32")
                        self.assertEqual(_f32_from_bytes(read_payload(sh, hdr, ent)), truth[scalar_key])

                    # conv1d transposed [C, 1, K] -> [C, K, 1].
                    conv_key = "model.layers.0.linear_attn.conv1d.weight"
                    conv_sh = out / wmap[conv_key]
                    conv_hdr = read_header(conv_sh)
                    conv_ent = conv_hdr.entry(conv_key)
                    self.assertEqual(conv_ent.shape, (256, 4, 1))
                    self.assertEqual(_bf16_bytes_to_f32(read_payload(conv_sh, conv_hdr, conv_ent)), truth[conv_key])

                    # Zero-centered norms received +1.0 fold; linear_attn.norm.weight did NOT.
                    for nk in (
                        "model.norm.weight",
                        "model.layers.0.input_layernorm.weight",
                        "model.layers.0.post_attention_layernorm.weight",
                        "model.layers.1.input_layernorm.weight",
                        "model.layers.1.post_attention_layernorm.weight",
                        "model.layers.1.self_attn.q_norm.weight",
                        "model.layers.1.self_attn.k_norm.weight",
                    ):
                        sh = out / wmap[nk]
                        hdr = read_header(sh)
                        actual = _bf16_bytes_to_f32(read_payload(sh, hdr, hdr.entry(nk)))
                        expected = [
                            _bf16_bytes_to_f32(_bf16_bytes_from_f32([v + 1.0]))[0]
                            for v in truth[nk]
                        ]
                        self.assertEqual(actual, expected, f"norm +1.0 mismatch on {nk}")

                    # Split-halves MoE switch_mlp.{gate_proj,up_proj,down_proj} accuracy.
                    for proj in ("gate_proj", "up_proj", "down_proj"):
                        mbase = f"model.layers.0.mlp.switch_mlp.{proj}"
                        msh = out / wmap[f"{mbase}.weight"]
                        mhdr = read_header(msh)
                        mw = mhdr.entry(f"{mbase}.weight")
                        ms = mhdr.entry(f"{mbase}.scales")
                        mb = mhdr.entry(f"{mbase}.biases")
                        self.assertEqual(mw.shape[0], 4)
                        mdeq = dequantize_block_stdlib(
                            read_payload(msh, mhdr, mw),
                            read_payload(msh, mhdr, ms),
                            read_payload(msh, mhdr, mb),
                            (mw.shape[0] * mw.shape[1], ms.shape[2] * 64),
                            group_size=64,
                            bits=base_bits,
                        )
                        merr = max(abs(a - b) for a, b in zip(mdeq, truth[f"{mbase}.weight"]))
                        self.assertLessEqual(merr, 0.15, f"{preset} {proj} error {merr}")

                    prof = json.loads((out / "profile.json").read_text(encoding="utf-8"))
                    self.assertEqual(prof["crate_path"], CLOVER_CRATE_PATH)
                    self.assertEqual(prof["norm_weight_centering"], "one_centered")

                    # Runtime files preserved.
                    self.assertTrue((out / "generation_config.json").is_file())
                    self.assertTrue((out / "chat_template.jinja").is_file())
                    self.assertTrue((out / "tokenizer.json").is_file())
                    self.assertTrue((out / "tokenizer_config.json").is_file())

    def test_already_sanitized_mlx_clover_checkpoint_is_not_double_shifted(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src_mlx, truth = _build_mini_clover_checkpoint(
                tmp_path / "src_mlx", already_mlx_layout=True
            )
            out = tmp_path / "out_mlx"
            convert_model(src_mlx, out, preset="q4-dynamic", quantize_backend="stdlib")
            self.assertEqual(validate_output(out), ())

            wmap = json.loads((out / SAFETENSORS_INDEX_NAME).read_text(encoding="utf-8"))["weight_map"]
            for nk in (
                "model.norm.weight",
                "model.layers.0.input_layernorm.weight",
                "model.layers.0.linear_attn.norm.weight",
                "model.layers.1.self_attn.q_norm.weight",
            ):
                sh = out / wmap[nk]
                hdr = read_header(sh)
                actual = _bf16_bytes_to_f32(read_payload(sh, hdr, hdr.entry(nk)))
                self.assertEqual(actual, truth[nk], f"double-shifted {nk}")

    def test_clover_validator_negative_controls(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src, _ = _build_mini_clover_checkpoint(tmp_path / "src")
            base_out = tmp_path / "valid_out"
            convert_model(src, base_out, preset="q4-dynamic", quantize_backend="stdlib")
            self.assertEqual(validate_output(base_out), ())

            def _rewrite_shard_mutate(out_dir: Path, mutator):
                idx = json.loads((out_dir / "index.json").read_text(encoding="utf-8"))
                st_idx = json.loads((out_dir / SAFETENSORS_INDEX_NAME).read_text(encoding="utf-8"))
                wmap = idx["weight_map"]
                for sname in sorted(set(wmap.values())):
                    spath = out_dir / sname
                    hdr = read_header(spath)
                    entries = [
                        [e.name, e.dtype, list(e.shape), read_payload(spath, hdr, e)]
                        for e in hdr.entries
                    ]
                    mutator(entries, wmap, idx, st_idx)
                    _write_raw_shard(spath, [tuple(e) for e in entries], pad_header_to_64=True)
                total = sum(
                    read_header(out_dir / sn).region_bytes
                    for sn in sorted(set(wmap.values()))
                )
                idx["metadata"]["total_size"] = total
                st_idx["metadata"]["total_size"] = total
                (out_dir / "index.json").write_text(json.dumps(idx, indent=2), encoding="utf-8")
                (out_dir / SAFETENSORS_INDEX_NAME).write_text(json.dumps(st_idx, indent=2), encoding="utf-8")

            import shutil

            # 1. Missing BD-GDN conv_right_weight -> rejected.
            out_missing = tmp_path / "out_missing_bd"
            shutil.copytree(base_out, out_missing)

            def _drop_conv_right(entries, wmap, idx, st_idx):
                entries[:] = [e for e in entries if e[0] != "model.layers.0.linear_attn.conv_right_weight"]
                wmap.pop("model.layers.0.linear_attn.conv_right_weight", None)
                st_idx["weight_map"].pop("model.layers.0.linear_attn.conv_right_weight", None)

            _rewrite_shard_mutate(out_missing, _drop_conv_right)
            findings = validate_output(out_missing)
            self.assertTrue(
                any("conv_right_weight" in str(f) for f in findings),
                f"expected missing conv_right_weight finding, got {findings}",
            )

            # 2. Quantized BD-GDN scalar (U32) -> rejected.
            out_quant_bd = tmp_path / "out_quant_bd"
            shutil.copytree(base_out, out_quant_bd)

            def _quantize_bd_scalar(entries, wmap, idx, st_idx):
                for e in entries:
                    if e[0] == "model.layers.0.linear_attn.bd_softmax_logit_scale":
                        e[1] = "U32"
                        e[2] = [8]
                        e[3] = b"\x00" * 32

            _rewrite_shard_mutate(out_quant_bd, _quantize_bd_scalar)
            findings = validate_output(out_quant_bd)
            self.assertTrue(
                any("bd_softmax_logit_scale" in str(f) for f in findings),
                f"expected quantized bd_softmax_logit_scale finding, got {findings}",
            )

            # 3. Unsanitized zero-centered backbone norms (mean ~ 0.0) -> rejected.
            out_zero_norm = tmp_path / "out_zero_norm"
            shutil.copytree(base_out, out_zero_norm)

            def _zero_norms(entries, wmap, idx, st_idx):
                for e in entries:
                    if e[0].endswith(("input_layernorm.weight", "post_attention_layernorm.weight")):
                        e[3] = _bf16_bytes_from_f32([0.0] * e[2][0])

            _rewrite_shard_mutate(out_zero_norm, _zero_norms)
            findings = validate_output(out_zero_norm)
            self.assertTrue(
                any("zero-centered" in f.detail.lower() or "rmsnorm" in f.detail.lower() for f in findings),
                f"expected unsanitized RMSNorm finding, got {findings}",
            )

            # 4. Double-shifted linear_attn.norm.weight (mean ~ 2.0) -> rejected.
            out_double_gdn = tmp_path / "out_double_gdn"
            shutil.copytree(base_out, out_double_gdn)

            def _double_gdn_norm(entries, wmap, idx, st_idx):
                for e in entries:
                    if e[0].endswith(".linear_attn.norm.weight"):
                        e[3] = _bf16_bytes_from_f32([2.05] * e[2][0])

            _rewrite_shard_mutate(out_double_gdn, _double_gdn_norm)
            findings = validate_output(out_double_gdn)
            self.assertTrue(
                any("linear_attn.norm.weight" in str(f) for f in findings),
                f"expected double-shifted linear_attn.norm.weight finding, got {findings}",
            )

            # 5. Corrupt generation_config.json, chat_template.jinja, tokenizer.json -> rejected.
            out_bad_rt = tmp_path / "out_bad_rt"
            shutil.copytree(base_out, out_bad_rt)
            (out_bad_rt / "generation_config.json").write_text("{bad json", encoding="utf-8")
            (out_bad_rt / "chat_template.jinja").write_text("   ", encoding="utf-8")
            (out_bad_rt / "tokenizer.json").write_text("{}", encoding="utf-8")
            findings = validate_output(out_bad_rt)
            files = {f.file for f in findings}
            self.assertIn("generation_config.json", files)
            self.assertIn("chat_template.jinja", files)
            self.assertIn("tokenizer.json", files)

            # 6. Invalid top_p and {% generation %} tag in chat_template.jinja -> rejected.
            out_bad_rt2 = tmp_path / "out_bad_rt2"
            shutil.copytree(base_out, out_bad_rt2)
            gen_doc = json.loads((out_bad_rt2 / "generation_config.json").read_text(encoding="utf-8"))
            gen_doc["top_p"] = 2.0
            (out_bad_rt2 / "generation_config.json").write_text(json.dumps(gen_doc), encoding="utf-8")
            (out_bad_rt2 / "chat_template.jinja").write_text(
                "{% generation %}{{ m }}{% endgeneration %}", encoding="utf-8"
            )
            findings2 = validate_output(out_bad_rt2)
            files2 = {f.file for f in findings2}
            self.assertIn("generation_config.json", files2)
            self.assertIn("chat_template.jinja", files2)

            # 7. Un-transposed conv1d.weight [C, 1, 4] and quantized mlp.gate.weight -> rejected.
            out_bad_tensors = tmp_path / "out_bad_tensors"
            shutil.copytree(base_out, out_bad_tensors)

            def _corrupt_conv_and_gate(entries, wmap, idx, st_idx):
                for e in entries:
                    if e[0] == "model.layers.0.linear_attn.conv1d.weight":
                        e[2] = [256, 1, 4]
                    elif e[0] == "model.layers.0.mlp.gate.weight":
                        e[1] = "U32"
                        e[2] = [4, 2]
                        e[3] = b"\x00" * 32

            _rewrite_shard_mutate(out_bad_tensors, _corrupt_conv_and_gate)
            findings3 = validate_output(out_bad_tensors)
            keys3 = {f.key for f in findings3}
            self.assertIn("model.layers.0.linear_attn.conv1d.weight", keys3)
            self.assertIn("model.layers.0.mlp.gate.weight", keys3)

    def test_clover_portable_model_card_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Even when local source dir has no README.md and --source-repo is omitted,
            # Clover defaults to Diffuspace/Clover-35B-A3B-Preview + apache-2.0.
            src, _ = _build_mini_clover_checkpoint(tmp_path / "src_local", include_readme=False)
            out = tmp_path / "out_card"
            convert_model(src, out, preset="q4-dynamic", quantize_backend="stdlib")
            card = (out / "README.md").read_text(encoding="utf-8")
            self.assertIn("license: apache-2.0", card)
            self.assertIn("pipeline_tag: text-generation", card)
            self.assertIn(f"base_model:\n  - {CLOVER_SOURCE_REPO}", card)
            self.assertIn("base_model_relation: quantized", card)
            self.assertIn("conv_right_weight", card)
            self.assertNotIn(str(tmp_path), card)
            prof = json.loads((out / "profile.json").read_text(encoding="utf-8"))
            self.assertEqual(prof.get("source_repo"), CLOVER_SOURCE_REPO)

            # Explicit --source-repo overrides default provenance in both profile.json and README.md.
            out_ft = tmp_path / "out_ft"
            convert_model(
                src,
                out_ft,
                preset="q4-dynamic",
                quantize_backend="stdlib",
                source_repo="custom-org/clover-finetune",
            )
            prof_ft = json.loads((out_ft / "profile.json").read_text(encoding="utf-8"))
            self.assertEqual(prof_ft.get("source_repo"), "custom-org/clover-finetune")
            card_ft = (out_ft / "README.md").read_text(encoding="utf-8")
            self.assertIn("base_model:\n  - custom-org/clover-finetune", card_ft)

            rendered = render_model_card(
                source_label=CLOVER_SOURCE_REPO,
                quantization={"mode": "affine", "bits": 5, "group_size": 64},
                method="rtn",
                preset="q5-dynamic",
                source_license="apache-2.0",
                model_type=CLOVER_MODEL_TYPE,
                is_vlm=False,
            )
            self.assertIn(f"  - {CLOVER_SOURCE_REPO}", rendered)
            self.assertIn("base_model_relation: quantized", rendered)
            self.assertIn("license: apache-2.0", rendered)

    def test_unaligned_source_shards_convert_to_aligned_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src, _ = _build_mini_clover_checkpoint(tmp_path / "src_unaligned")
            # Force data_start % 16 == 8 on every source shard (matching raw Clover shards).
            for st_path in sorted(src.glob("*.safetensors")):
                hdr = read_header(st_path)
                entries = [
                    (e.name, e.dtype, list(e.shape), read_payload(st_path, hdr, e))
                    for e in hdr.entries
                ]
                doc = {}
                body = bytearray()
                off = 0
                for name, dtype, shape, payload in entries:
                    doc[name] = {
                        "dtype": dtype,
                        "shape": shape,
                        "data_offsets": [off, off + len(payload)],
                    }
                    off += len(payload)
                    body.extend(payload)
                hdr_bytes = json.dumps(doc, separators=(",", ":")).encode("utf-8")
                pad_needed = (8 - ((8 + len(hdr_bytes)) % 16)) % 16
                hdr_bytes += b" " * pad_needed
                assert (8 + len(hdr_bytes)) % 16 == 8
                st_path.write_bytes(
                    struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(body)
                )

            out = tmp_path / "out_aligned"
            convert_model(src, out, preset="q4-dynamic", quantize_backend="stdlib")
            self.assertEqual(validate_output(out), ())
            for out_st in sorted(out.glob("*.safetensors")):
                hdr = read_header(out_st)
                self.assertEqual(hdr.data_start % ALIGNMENT, 0)

    def test_clover_cli_convert_and_validate_end_to_end(self):
        import contextlib
        import io
        from unittest import mock
        from convert.cli import main

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src, _ = _build_mini_clover_checkpoint(tmp_path / "src_cli")
            out = tmp_path / "out_cli"

            out_buf = io.StringIO()
            err_buf = io.StringIO()

            def _stdlib_convert(*args, **kwargs):
                kwargs["quantize_backend"] = "stdlib"
                return convert_model(*args, **kwargs)

            with (
                mock.patch("convert.cli.convert_model", side_effect=_stdlib_convert),
                contextlib.redirect_stdout(out_buf),
                contextlib.redirect_stderr(err_buf),
            ):
                code = main(
                    [
                        "convert",
                        "--source",
                        str(src),
                        "--out",
                        str(out),
                        "--preset",
                        "q5-dynamic",
                        "--preserve-sensitive",
                        "gates",
                    ]
                )
            self.assertEqual(code, 0, err_buf.getvalue())

            val_out = io.StringIO()
            val_err = io.StringIO()
            with contextlib.redirect_stdout(val_out), contextlib.redirect_stderr(val_err):
                vcode = main(["validate", "--out", str(out)])
            self.assertEqual(vcode, 0, val_err.getvalue())
            self.assertIn("satisfies every checked rule", val_out.getvalue())

    def test_clover_refuses_unsupported_awq_and_hadamard(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src, _ = _build_mini_clover_checkpoint(tmp_path / "src")
            with self.assertRaises(DriveError):
                convert_model(src, tmp_path / "out_awq", method="awq")
            with self.assertRaises(DriveError):
                convert_model(src, tmp_path / "out_had", hadamard=True)


if __name__ == "__main__":
    unittest.main()
