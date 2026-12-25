"""Offline unit tests for `qwen4_moe` conversion, universal MLX sanitization, and validation.

Exercises:
- `load_config` acceptance/refusal for `Qwen4MoeForConditionalGeneration` and `Qwen4MoeForCausalLM`
- `manifest_qwen4.toml` parsing, mutual disjointness, and auto-selection
- Dynamic presets (`q4-dynamic`, `q5-dynamic`, `q6-dynamic`, `q8-dynamic`)
- Full multi-shard synthetic HF BF16 conversion:
  - Pure MLX 64B-header-padded layout with zero `__genie_align_*` keys,
    `data_start % 64 == 0`, GPU weight `file_offset % 16 == 0`, and standard
    `model.safetensors.index.json`
  - Key prefix normalization (`model.language_model.* -> model.*`,
    `model.visual.* -> vision_tower.*`)
  - Pre-folding `+1.0` into the 8 zero-centered norm families while NEVER
    shifting `linear_attn.norm.weight`
  - Transposing `linear_attn.conv1d.weight` and `ple.conv1d.weight` from
    `[C, 1, K]` to `[C, K, 1]`
  - Streaming split of fused `mlp.experts.gate_up_proj` and rename of
    `mlp.experts.down_proj` into `mlp.switch_mlp.{gate_proj,up_proj,down_proj}`
  - Merging `input_mix_weight_down` + `block_inject_weight` across shards into
    folded `input_mix_weight_down` AND emitting matching `block_inject_weight`
    override aliases in `config.json` (oMLX compatibility)
  - Streaming cross-shard PLE `ngram_embedding.shard_{0..N-1}` split into
    per-head `ngram_embedding.{0..H-1}` with exact prime row counts and
    dropping config-rebuilt hash constants
  - Dropping `mtp.*` and bundling `--speculator` into `<out>/speculator/`
  - No double `+1.0` fold when source is already one-centered `mlx-lm` layout
  - Negative controls (bad `ngram_heads_vocab_sizes`, missing `block_inject_weight`
    override alias in `config.json`, leaked raw HF key).
"""

import json
import math
import struct
import tempfile
import unittest
from pathlib import Path

from convert.convert.classify import classify_keys
from convert.convert.drive import convert_model
from convert.convert.layout import ALIGNMENT, PAD_PREFIX, WEIGHT_ALIGNMENT
from convert.convert.manifest import (
    QWEN4_MANIFEST_PATH,
    QWEN4_MODEL_TYPE,
    default_manifest_path_for_config,
    load as load_manifest,
    resolve_precision_plan,
    validate_against_keys,
)
from convert.convert.profile import (
    ConfigError,
    is_qwen4_config,
    load_config,
)
from convert.convert.quantize import dequantize_block_stdlib, f32_to_bf16_u16
from convert.convert.models.qwen4 import (
    DEFAULT_QWEN4_CHAT_TEMPLATE,
    QWEN4_ARCHITECTURE,
    QWEN4_CRATE_PATH,
    QWEN4_TEXT_MODEL_TYPE,
    QWEN4_TEXT_ONLY_ARCHITECTURE,
    Qwen4ConvertError,
    compute_ple_head_vocab_sizes,
)
from convert.convert.reader import read_header, read_payload
from convert.convert.validate import validate_output

from .test_mixed_precision import _bf16_payload, _write_safetensors
from .test_speculator import _build_speculator_dir


def _bf16_bytes_from_f32(values: list[float]) -> bytes:
    return struct.pack(f"<{len(values)}H", *(f32_to_bf16_u16(v) for v in values))


def _bf16_bytes_to_f32(raw: bytes) -> list[float]:
    u16s = struct.unpack(f"<{len(raw) // 2}H", raw)
    return [struct.unpack("<f", struct.pack("<I", u << 16))[0] for u in u16s]


def _i64_bytes(values: list[int]) -> bytes:
    return struct.pack(f"<{len(values)}q", *values)


def _build_mini_qwen4_checkpoint(
    root: Path,
    *,
    already_mlx_layout: bool = False,
    bad_ple_sizes_const: bool = False,
    include_mtp: bool = True,
) -> tuple[Path, dict[str, list[float]]]:
    """Build a synthetic multi-shard Qwen4 MoE VLM checkpoint (2 linear + 1 full layer)."""
    root.mkdir(parents=True, exist_ok=True)

    hidden = 64
    hc_count = 4
    hc_lowrank = 64
    hc_dim = hc_count * hidden  # 256 (divisible by 64)
    num_experts = 2
    moe_inter = 64
    shared_inter = 64
    # Tiny PLE config: 2 heads (ngram_size=2, heads_per_ngram=2), base=10 -> primes (11, 13), sum=24, padded to 32 across 4 shards of 8 rows.
    # head_dim=128 matches Qwen/Qwen4-35B-A3B so 5-bit packed row_bytes=80 is 16B-aligned even for odd prime row counts.
    ngram_size = 2
    heads_per_ngram = 2
    ngram_base = 10
    head_dim = 128
    ple_embed_dim = 2 * head_dim  # 256
    split_ngram_parts = 4

    config = {
        "architectures": [QWEN4_ARCHITECTURE],
        "model_type": QWEN4_MODEL_TYPE,
        "tie_word_embeddings": False,
        "text_config": {
            "model_type": QWEN4_TEXT_MODEL_TYPE,
            "num_hidden_layers": 3,
            "layer_types": ["linear_attention", "linear_attention", "full_attention"],
            "hidden_size": hidden,
            "moe_intermediate_size": moe_inter,
            "shared_expert_intermediate_size": shared_inter,
            "num_experts": num_experts,
            "num_experts_per_tok": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "hc_count": hc_count,
            "hc_lowrank": hc_lowrank,
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 32,
            "linear_conv_kernel_dim": 4,
            "ple_conv_kernel_size": 4,
            "ple_embed_dim": ple_embed_dim,
            "ple_layer_ids": [2],  # 1-indexed -> layer 1
            "ngram_size": ngram_size,
            "heads_per_ngram": heads_per_ngram,
            "ngram_vocab_size_base": ngram_base,
            "make_ngram_vocab_size_divisible_by": 16,
            "split_ngram_parts": split_ngram_parts,
            "vocab_size": 32,
            "eos_token_id": 1,
            "mtp_num_hidden_layers": 1 if include_mtp else 0,
            "tie_word_embeddings": False,
        },
        "vision_config": {
            "model_type": "qwen4_moe_vision",
            "hidden_size": 32,
            "intermediate_size": 64,
        },
    }
    (root / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (root / "generation_config.json").write_text(
        json.dumps({"temperature": 0.7}), encoding="utf-8"
    )
    (root / "tokenizer.json").write_text("{}", encoding="utf-8")
    (root / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (root / "chat_template.jinja").write_text("{{ bos_token }}", encoding="utf-8")
    (root / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    (root / "README.md").write_text(
        "---\nlicense: apache-2.0\nlicense_link: https://www.apache.org/licenses/LICENSE-2.0\n---\n# Qwen4\n",
        encoding="utf-8",
    )

    head_sizes = compute_ple_head_vocab_sizes(config["text_config"], ple_layer_index=0)
    assert head_sizes == (11, 13)

    text_pfx = "model." if already_mlx_layout else "model.language_model."
    vis_pfx = "vision_tower." if already_mlx_layout else "model.visual."

    shard1: list[tuple[str, str, tuple[int, ...], bytes]] = []
    shard2: list[tuple[str, str, tuple[int, ...], bytes]] = []
    shard3: list[tuple[str, str, tuple[int, ...], bytes]] = []
    truth: dict[str, list[float]] = {}

    # Embeddings, lm_head, final hyper_connection_mixer, vision tower.
    shard1.append((f"{text_pfx}embed_tokens.weight", "BF16", (32, hidden), _bf16_payload(32 * hidden, 1)))
    shard1.append(("lm_head.weight", "BF16", (32, hidden), _bf16_payload(32 * hidden, 2)))

    mixer_norm_vals = [0.25 + 0.01 * (i % 7) for i in range(hc_dim)]
    mixer_norm_raw = _bf16_bytes_from_f32(mixer_norm_vals)
    truth["model.hyper_connection_mixer.hc_norm.weight"] = _bf16_bytes_to_f32(mixer_norm_raw)
    shard1.append((f"{text_pfx}hyper_connection_mixer.hc_norm.weight", "BF16", (hc_dim,), mixer_norm_raw))
    shard1.append((f"{text_pfx}hyper_connection_mixer.input_mix_weight_down.weight", "BF16", (hc_lowrank, hc_dim), _bf16_payload(hc_lowrank * hc_dim, 3)))
    shard1.append((f"{text_pfx}hyper_connection_mixer.input_mix_weight_up.weight", "BF16", (hc_dim, hc_lowrank), _bf16_payload(hc_dim * hc_lowrank, 4)))

    # Vision tower weights (preserved in BF16 under vision_tower.*).
    shard1.append((f"{vis_pfx}patch_embed.proj.weight", "BF16", (32, 3, 2, 4, 4), _bf16_payload(32 * 3 * 2 * 4 * 4, 5)))
    shard1.append((f"{vis_pfx}blocks.0.norm1.weight", "BF16", (32,), _bf16_payload(32, 6)))

    for layer_idx, kind in enumerate(config["text_config"]["layer_types"]):
        lp = f"{text_pfx}layers.{layer_idx}"
        canon_lp = f"model.layers.{layer_idx}"

        # Hyper-connections (put block_inject_weight in shard2 to verify cross-shard merge!).
        for hc_slot in ("attn_hyper_connection", "mlp_hyper_connection"):
            hc_norm_vals = [0.1 * ((i + layer_idx) % 5) - 0.15 for i in range(hc_dim)]
            hc_norm_raw = _bf16_bytes_from_f32(hc_norm_vals)
            truth[f"{canon_lp}.{hc_slot}.hc_norm.weight"] = _bf16_bytes_to_f32(hc_norm_raw)
            shard1.append((f"{lp}.{hc_slot}.hc_norm.weight", "BF16", (hc_dim,), hc_norm_raw))

            down_vals = [(((r * 13 + c * 3 + layer_idx) % 29) - 14) * 0.05 for r in range(hc_lowrank) for c in range(hc_dim)]
            inj_vals = [(((r * 17 + c * 5 + layer_idx) % 23) - 11) * 0.06 for r in range(hc_count) for c in range(hc_dim)]
            down_raw = _bf16_bytes_from_f32(down_vals)
            inj_raw = _bf16_bytes_from_f32(inj_vals)
            if already_mlx_layout:
                merged_raw = down_raw + inj_raw
                shard1.append((f"{lp}.{hc_slot}.input_mix_weight_down.weight", "BF16", (hc_lowrank + hc_count, hc_dim), merged_raw))
            else:
                shard1.append((f"{lp}.{hc_slot}.input_mix_weight_down.weight", "BF16", (hc_lowrank, hc_dim), down_raw))
                shard2.append((f"{lp}.{hc_slot}.block_inject_weight.weight", "BF16", (hc_count, hc_dim), inj_raw))
            truth[f"{canon_lp}.{hc_slot}.input_mix_weight_down.weight"] = (
                _bf16_bytes_to_f32(down_raw) + _bf16_bytes_to_f32(inj_raw)
            )
            shard1.append((f"{lp}.{hc_slot}.input_mix_weight_up.weight", "BF16", (hc_dim, hc_lowrank), _bf16_payload(hc_dim * hc_lowrank, 10 + layer_idx)))

        if kind == "linear_attention":
            conv_shape = (128, 4, 1) if already_mlx_layout else (128, 1, 4)
            conv_raw = _bf16_payload(128 * 4, 20 + layer_idx)
            truth[f"{canon_lp}.linear_attn.conv1d.weight"] = _bf16_bytes_to_f32(conv_raw)
            shard1.append((f"{lp}.linear_attn.conv1d.weight", "BF16", conv_shape, conv_raw))
            shard1.append((f"{lp}.linear_attn.A_log", "BF16", (8,), _bf16_payload(8, 21 + layer_idx)))
            shard1.append((f"{lp}.linear_attn.dt_bias", "BF16", (8,), _bf16_payload(8, 22 + layer_idx)))
            # linear_attn.norm.weight MUST NEVER receive +1.0!
            gdn_norm_vals = [0.95 + 0.01 * (i % 5) for i in range(16)]
            gdn_norm_raw = _bf16_bytes_from_f32(gdn_norm_vals)
            truth[f"{canon_lp}.linear_attn.norm.weight"] = _bf16_bytes_to_f32(gdn_norm_raw)
            shard1.append((f"{lp}.linear_attn.norm.weight", "BF16", (16,), gdn_norm_raw))
            shard1.append((f"{lp}.linear_attn.in_proj_qkv.weight", "BF16", (128, hidden), _bf16_payload(128 * hidden, 23 + layer_idx)))
            shard1.append((f"{lp}.linear_attn.in_proj_z.weight", "BF16", (64, hidden), _bf16_payload(64 * hidden, 24 + layer_idx)))
            shard1.append((f"{lp}.linear_attn.in_proj_a.weight", "BF16", (8, hidden), _bf16_payload(8 * hidden, 25 + layer_idx)))
            shard1.append((f"{lp}.linear_attn.in_proj_b.weight", "BF16", (8, hidden), _bf16_payload(8 * hidden, 26 + layer_idx)))
            shard1.append((f"{lp}.linear_attn.out_proj.weight", "BF16", (hidden, 64), _bf16_payload(hidden * 64, 27 + layer_idx)))
        else:
            for norm_name in (
                "self_attn.q_norm.weight",
                "self_attn.k_norm.weight",
                "self_attn.indexer.q_layernorm.weight",
                "self_attn.indexer.k_layernorm.weight",
            ):
                n_vals = [0.2 + 0.02 * (i % 7) for i in range(16)]
                n_raw = _bf16_bytes_from_f32(n_vals)
                truth[f"{canon_lp}.{norm_name}"] = _bf16_bytes_to_f32(n_raw)
                shard1.append((f"{lp}.{norm_name}", "BF16", (16,), n_raw))
            shard1.append((f"{lp}.self_attn.q_proj.weight", "BF16", (64, hidden), _bf16_payload(64 * hidden, 30)))
            shard1.append((f"{lp}.self_attn.k_proj.weight", "BF16", (32, hidden), _bf16_payload(32 * hidden, 31)))
            shard1.append((f"{lp}.self_attn.v_proj.weight", "BF16", (32, hidden), _bf16_payload(32 * hidden, 32)))
            shard1.append((f"{lp}.self_attn.o_proj.weight", "BF16", (hidden, 64), _bf16_payload(hidden * 64, 33)))
            shard1.append((f"{lp}.self_attn.indexer.index_qk_proj.weight", "BF16", (96, hidden), _bf16_payload(96 * hidden, 34)))

        # MoE router (BF16 preserved), shared expert, and routed experts (fused gate_up_proj + down_proj).
        shard1.append((f"{lp}.mlp.gate.weight", "BF16", (num_experts, hidden), _bf16_payload(num_experts * hidden, 40 + layer_idx)))
        shard1.append((f"{lp}.mlp.shared_expert.gate_proj.weight", "BF16", (shared_inter, hidden), _bf16_payload(shared_inter * hidden, 41 + layer_idx)))
        shard1.append((f"{lp}.mlp.shared_expert.up_proj.weight", "BF16", (shared_inter, hidden), _bf16_payload(shared_inter * hidden, 42 + layer_idx)))
        shard1.append((f"{lp}.mlp.shared_expert.down_proj.weight", "BF16", (hidden, shared_inter), _bf16_payload(hidden * shared_inter, 43 + layer_idx)))
        shard1.append((f"{lp}.mlp.shared_expert_gate.weight", "BF16", (1, hidden), _bf16_payload(hidden, 44 + layer_idx)))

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
        down_raw = _bf16_payload(num_experts * hidden * moe_inter, 50 + layer_idx)
        truth[f"{canon_lp}.mlp.switch_mlp.gate_proj.weight"] = gate_truth
        truth[f"{canon_lp}.mlp.switch_mlp.up_proj.weight"] = up_truth
        truth[f"{canon_lp}.mlp.switch_mlp.down_proj.weight"] = _bf16_bytes_to_f32(down_raw)
        if already_mlx_layout:
            shard2.append((f"{lp}.mlp.switch_mlp.gate_proj.weight", "BF16", (num_experts, moe_inter, hidden), _bf16_bytes_from_f32(gate_truth)))
            shard2.append((f"{lp}.mlp.switch_mlp.up_proj.weight", "BF16", (num_experts, moe_inter, hidden), _bf16_bytes_from_f32(up_truth)))
            shard2.append((f"{lp}.mlp.switch_mlp.down_proj.weight", "BF16", (num_experts, hidden, moe_inter), down_raw))
        else:
            shard2.append((f"{lp}.mlp.experts.gate_up_proj", "BF16", (num_experts, 2 * moe_inter, hidden), bytes(gate_up_raw)))
            shard2.append((f"{lp}.mlp.experts.down_proj", "BF16", (num_experts, hidden, moe_inter), down_raw))

        # Layer 1 PLE module.
        if layer_idx == 1:
            ple_conv_shape = (hc_dim, 4, 1) if already_mlx_layout else (hc_dim, 1, 4)
            ple_conv_raw = _bf16_payload(hc_dim * 4, 60)
            truth[f"{canon_lp}.ple.conv1d.weight"] = _bf16_bytes_to_f32(ple_conv_raw)
            shard1.append((f"{lp}.ple.conv1d.weight", "BF16", ple_conv_shape, ple_conv_raw))
            for pn in ("norm_conv.weight", "norm_key.weight", "norm_query.weight"):
                pn_vals = [0.05 * ((i % 9) - 4) for i in range(hc_dim)]
                pn_raw = _bf16_bytes_from_f32(pn_vals)
                truth[f"{canon_lp}.ple.{pn}"] = _bf16_bytes_to_f32(pn_raw)
                shard1.append((f"{lp}.ple.{pn}", "BF16", (hc_dim,), pn_raw))
            shard1.append((f"{lp}.ple.key_proj.weight", "BF16", (hc_dim, ple_embed_dim), _bf16_payload(hc_dim * ple_embed_dim, 61)))
            shard1.append((f"{lp}.ple.value_proj.weight", "BF16", (hidden, ple_embed_dim), _bf16_payload(hidden * ple_embed_dim, 62)))

            # Build full 32-row flat PLE table (24 real rows = 11 + 13, plus 8 tail padding rows).
            total_ple_rows = 32
            all_ple_rows: list[list[float]] = []
            for r in range(total_ple_rows):
                row_vals = [((r + 1) * 0.07 + ((c % 11) - 5) * 0.03) for c in range(head_dim)]
                all_ple_rows.append(row_vals)
            h0_raw = _bf16_bytes_from_f32([v for row in all_ple_rows[:11] for v in row])
            h1_raw = _bf16_bytes_from_f32([v for row in all_ple_rows[11:24] for v in row])
            truth[f"{canon_lp}.ple.ple_embedding.ngram_embedding.0.weight"] = _bf16_bytes_to_f32(h0_raw)
            truth[f"{canon_lp}.ple.ple_embedding.ngram_embedding.1.weight"] = _bf16_bytes_to_f32(h1_raw)

            if already_mlx_layout:
                shard2.append((f"{lp}.ple.ple_embedding.ngram_embedding.0.weight", "BF16", (11, head_dim), h0_raw))
                shard3.append((f"{lp}.ple.ple_embedding.ngram_embedding.1.weight", "BF16", (13, head_dim), h1_raw))
            else:
                # 4 flat shards of 8 rows each, split across shard2 and shard3!
                rows_per_part = total_ple_rows // split_ngram_parts
                for part_idx in range(split_ngram_parts):
                    part_rows = all_ple_rows[part_idx * rows_per_part : (part_idx + 1) * rows_per_part]
                    part_raw = _bf16_bytes_from_f32([v for row in part_rows for v in row])
                    target = shard2 if part_idx < 2 else shard3
                    target.append(
                        (
                            f"{lp}.ple.ple_embedding.ngram_embedding.shard_{part_idx}.weight",
                            "BF16",
                            (rows_per_part, head_dim),
                            part_raw,
                        )
                    )
                const_sizes = [11, 99] if bad_ple_sizes_const else list(head_sizes)
                shard1.append((f"{lp}.ple.ple_embedding.layer_multipliers", "I64", (2,), _i64_bytes([101, 203])))
                shard1.append((f"{lp}.ple.ple_embedding.ngram_heads_vocab_sizes", "I64", (2,), _i64_bytes(const_sizes)))
                shard1.append((f"{lp}.ple.ple_embedding.ngram_heads_offsets", "I64", (2,), _i64_bytes([0, 11])))

    if include_mtp:
        shard3.append(("mtp.fc_embedding.weight", "BF16", (hidden, hidden), _bf16_payload(hidden * hidden, 90)))
        shard3.append(("mtp.pre_fc_norm_hidden.weight", "BF16", (hidden,), _bf16_payload(hidden, 91)))

    s1, s2, s3 = (
        "model-00001-of-00003.safetensors",
        "model-00002-of-00003.safetensors",
        "model-00003-of-00003.safetensors",
    )
    _write_safetensors(root / s1, shard1)
    _write_safetensors(root / s2, shard2)
    _write_safetensors(root / s3, shard3)
    wmap = {k: s1 for k, _, _, _ in shard1}
    wmap.update({k: s2 for k, _, _, _ in shard2})
    wmap.update({k: s3 for k, _, _, _ in shard3})
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": wmap}, indent=2),
        encoding="utf-8",
    )
    return root, truth


class Qwen4ConverterTest(unittest.TestCase):
    def test_config_gate_and_manifest_presets(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, _ = _build_mini_qwen4_checkpoint(Path(tmp) / "src")
            cfg = load_config(src / "config.json")
            self.assertTrue(is_qwen4_config(cfg))
            self.assertEqual(default_manifest_path_for_config(cfg), QWEN4_MANIFEST_PATH)

            # Text-only Qwen4MoeForCausalLM also accepted.
            text_cfg = dict(cfg["text_config"])
            text_cfg["architectures"] = [QWEN4_TEXT_ONLY_ARCHITECTURE]
            text_cfg_path = Path(tmp) / "text_config.json"
            text_cfg_path.write_text(json.dumps(text_cfg), encoding="utf-8")
            loaded_text = load_config(text_cfg_path)
            self.assertTrue(is_qwen4_config(loaded_text))
            self.assertEqual(default_manifest_path_for_config(loaded_text), QWEN4_MANIFEST_PATH)

            # Bad vision model_type rejected.
            bad = json.loads((src / "config.json").read_text(encoding="utf-8"))
            bad["vision_config"]["model_type"] = "bad_vision"
            bad_path = Path(tmp) / "bad_config.json"
            bad_path.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_config(bad_path)

        manifest = load_manifest(QWEN4_MANIFEST_PATH)
        self.assertEqual(manifest.model_type, QWEN4_MODEL_TYPE)
        sample_keys = (
            "model.embed_tokens.weight",
            "lm_head.weight",
            "vision_tower.patch_embed.proj.weight",
            "model.hyper_connection_mixer.hc_norm.weight",
            "model.hyper_connection_mixer.input_mix_weight_down.weight",
            "model.hyper_connection_mixer.input_mix_weight_up.weight",
            "model.layers.0.attn_hyper_connection.hc_norm.weight",
            "model.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
            "model.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
            "model.layers.0.linear_attn.conv1d.weight",
            "model.layers.0.linear_attn.norm.weight",
            "model.layers.0.linear_attn.A_log",
            "model.layers.0.linear_attn.dt_bias",
            "model.layers.0.linear_attn.in_proj_qkv.weight",
            "model.layers.0.linear_attn.in_proj_z.weight",
            "model.layers.0.linear_attn.in_proj_a.weight",
            "model.layers.0.linear_attn.in_proj_b.weight",
            "model.layers.0.linear_attn.out_proj.weight",
            "model.layers.0.mlp.gate.weight",
            "model.layers.0.mlp.shared_expert.gate_proj.weight",
            "model.layers.0.mlp.shared_expert_gate.weight",
            "model.layers.0.mlp.switch_mlp.gate_proj.weight",
            "model.layers.1.ple.conv1d.weight",
            "model.layers.1.ple.norm_conv.weight",
            "model.layers.1.ple.key_proj.weight",
            "model.layers.1.ple.value_proj.weight",
            "model.layers.1.ple.ple_embedding.ngram_embedding.0.weight",
            "model.layers.2.self_attn.q_proj.weight",
            "model.layers.2.self_attn.q_norm.weight",
            "model.layers.2.self_attn.indexer.index_qk_proj.weight",
            "model.layers.2.self_attn.indexer.q_layernorm.weight",
        )
        validate_against_keys(manifest, sample_keys)
        cls = classify_keys(sample_keys, manifest)

        p4 = resolve_precision_plan(cls, manifest, preset="q4-dynamic")
        self.assertEqual(p4.base_bits, 4)
        self.assertEqual(p4.bits_by_key["model.layers.0.mlp.switch_mlp.gate_proj.weight"], 4)
        self.assertEqual(p4.bits_by_key["model.layers.1.ple.ple_embedding.ngram_embedding.0.weight"], 4)
        self.assertEqual(p4.bits_by_key["model.layers.2.self_attn.q_proj.weight"], 6)
        self.assertEqual(p4.bits_by_key["model.layers.0.linear_attn.in_proj_qkv.weight"], 6)
        self.assertEqual(p4.bits_by_key["model.layers.0.attn_hyper_connection.input_mix_weight_down.weight"], 8)
        self.assertEqual(p4.bits_by_key["model.layers.2.self_attn.indexer.index_qk_proj.weight"], 8)
        self.assertEqual(p4.bits_by_key["model.embed_tokens.weight"], 8)

        p5 = resolve_precision_plan(cls, manifest, preset="q5-dynamic")
        self.assertEqual(p5.base_bits, 5)
        self.assertEqual(p5.bits_by_key["model.layers.0.mlp.switch_mlp.gate_proj.weight"], 5)
        self.assertEqual(p5.bits_by_key["model.layers.1.ple.ple_embedding.ngram_embedding.0.weight"], 5)
        self.assertEqual(p5.bits_by_key["model.layers.2.self_attn.q_proj.weight"], 8)

        p8 = resolve_precision_plan(cls, manifest, preset="q8-dynamic")
        self.assertEqual(p8.base_bits, 8)
        self.assertEqual(p8.bits_by_key["model.layers.0.mlp.switch_mlp.gate_proj.weight"], 8)
        self.assertIs(p8.overrides["model.embed_tokens"], False)
        self.assertIs(p8.overrides["lm_head"], False)
        self.assertIs(p8.overrides["model.layers.2.self_attn.indexer.index_qk_proj"], False)

    def test_convert_qwen4_hf_to_universal_mlx_across_q4_q5_q8_dynamic_with_speculator(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src, truth = _build_mini_qwen4_checkpoint(tmp_path / "src_hf")
            spec_dir = _build_speculator_dir(tmp_path / "Qwen4-35B-A3B-Dflash2")

            for preset, base_bits, hc_bits in (
                ("q4-dynamic", 4, 8),
                ("q5-dynamic", 5, 8),
                ("q8-dynamic", 8, 8),
            ):
                with self.subTest(preset=preset):
                    out = tmp_path / f"out_{preset}"
                    summary = convert_model(
                        src,
                        out,
                        preset=preset,
                        speculator=spec_dir,
                        quantize_backend="stdlib",
                    )
                    self.assertEqual(summary["quantization"]["bits"], base_bits)
                    self.assertEqual(summary["mtp"]["retained"], False)
                    self.assertEqual(summary["mtp"]["reason"], "dropped (drafter bundled)")
                    self.assertEqual(summary["speculator"]["path"], "speculator")
                    self.assertTrue((out / "speculator" / "config.json").is_file())

                    findings = validate_output(out)
                    self.assertEqual(
                        findings, (), f"{preset} validation findings: {[str(f) for f in findings]}"
                    )

                    # Verify standard model.safetensors.index.json and pure MLX shard layout.
                    st_idx = json.loads(
                        (out / "model.safetensors.index.json").read_text(encoding="utf-8")
                    )
                    wmap = st_idx["weight_map"]
                    self.assertFalse(any(k.startswith(PAD_PREFIX) for k in wmap))
                    self.assertFalse(any(k.startswith("mtp.") for k in wmap))
                    self.assertFalse(any(k.startswith("model.language_model.") for k in wmap))
                    self.assertFalse(any(k.startswith("model.visual.") for k in wmap))
                    self.assertIn("vision_tower.patch_embed.proj.weight", wmap)
                    self.assertFalse(any(".block_inject_weight." in k for k in wmap))
                    self.assertFalse(any(".ngram_embedding.shard_" in k for k in wmap))
                    self.assertFalse(any("ngram_heads_vocab_sizes" in k for k in wmap))

                    for shard_name in sorted(set(wmap.values())):
                        hdr = read_header(out / shard_name)
                        self.assertEqual(hdr.data_start % ALIGNMENT, 0)
                        for entry in hdr.entries:
                            self.assertFalse(entry.name.startswith(PAD_PREFIX))
                            if entry.dtype == "U32" and len(entry.shape) >= 2:
                                self.assertEqual(
                                    (hdr.data_start + entry.relative_start) % WEIGHT_ALIGNMENT,
                                    0,
                                    f"{entry.name} not 16B-aligned",
                                )

                    # Verify norm +1.0 folding on ALL 8 families, and NEVER on linear_attn.norm.
                    folded_keys = (
                        "model.hyper_connection_mixer.hc_norm.weight",
                        "model.layers.0.attn_hyper_connection.hc_norm.weight",
                        "model.layers.0.mlp_hyper_connection.hc_norm.weight",
                        "model.layers.1.ple.norm_conv.weight",
                        "model.layers.1.ple.norm_key.weight",
                        "model.layers.1.ple.norm_query.weight",
                        "model.layers.2.self_attn.q_norm.weight",
                        "model.layers.2.self_attn.k_norm.weight",
                        "model.layers.2.self_attn.indexer.q_layernorm.weight",
                        "model.layers.2.self_attn.indexer.k_layernorm.weight",
                    )
                    for nk in folded_keys:
                        shard = out / wmap[nk]
                        hdr = read_header(shard)
                        actual = _bf16_bytes_to_f32(read_payload(shard, hdr, hdr.entry(nk)))
                        expected = [
                            _bf16_bytes_to_f32(_bf16_bytes_from_f32([v + 1.0]))[0]
                            for v in truth[nk]
                        ]
                        self.assertEqual(actual, expected, f"norm +1.0 mismatch on {nk}")

                    gdn_norm_key = "model.layers.0.linear_attn.norm.weight"
                    shard = out / wmap[gdn_norm_key]
                    hdr = read_header(shard)
                    actual_gdn = _bf16_bytes_to_f32(
                        read_payload(shard, hdr, hdr.entry(gdn_norm_key))
                    )
                    self.assertEqual(actual_gdn, truth[gdn_norm_key])

                    # Verify conv1d shape transposed [C, 1, K] -> [C, K, 1] for both linear_attn and ple.
                    for ck, expected_shape in (
                        ("model.layers.0.linear_attn.conv1d.weight", (128, 4, 1)),
                        ("model.layers.1.ple.conv1d.weight", (256, 4, 1)),
                    ):
                        shard = out / wmap[ck]
                        hdr = read_header(shard)
                        entry = hdr.entry(ck)
                        self.assertEqual(entry.shape, expected_shape)
                        self.assertEqual(
                            _bf16_bytes_to_f32(read_payload(shard, hdr, entry)),
                            truth[ck],
                        )

                    # Verify folded HC weight dequantizes accurately to [down; inject].
                    hc_base = "model.layers.0.attn_hyper_connection.input_mix_weight_down"
                    hc_shard = out / wmap[f"{hc_base}.weight"]
                    hc_hdr = read_header(hc_shard)
                    hc_w = hc_hdr.entry(f"{hc_base}.weight")
                    hc_s = hc_hdr.entry(f"{hc_base}.scales")
                    hc_b = hc_hdr.entry(f"{hc_base}.biases")
                    self.assertEqual(hc_w.shape[0], 68)  # hc_lowrank (64) + hc_count (4)
                    hc_deq = dequantize_block_stdlib(
                        read_payload(hc_shard, hc_hdr, hc_w),
                        read_payload(hc_shard, hc_hdr, hc_s),
                        read_payload(hc_shard, hc_hdr, hc_b),
                        (68, 256),
                        group_size=64,
                        bits=hc_bits,
                    )
                    hc_err = max(
                        abs(a - b)
                        for a, b in zip(hc_deq, truth[f"{hc_base}.weight"])
                    )
                    self.assertLessEqual(hc_err, 0.02)

                    # Verify oMLX block_inject_weight alias in config.json when HC has an override!
                    out_cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
                    q_cfg = out_cfg["quantization"]
                    if hc_bits != base_bits:
                        self.assertEqual(
                            q_cfg["model.layers.0.attn_hyper_connection.input_mix_weight_down"],
                            {"bits": hc_bits, "group_size": 64},
                        )
                        self.assertEqual(
                            q_cfg["model.layers.0.attn_hyper_connection.block_inject_weight"],
                            {"bits": hc_bits, "group_size": 64},
                        )

                    # Verify split MoE switch_mlp.{gate_proj,up_proj,down_proj} dequantization accuracy.
                    for proj in ("gate_proj", "up_proj", "down_proj"):
                        mbase = f"model.layers.0.mlp.switch_mlp.{proj}"
                        mshard = out / wmap[f"{mbase}.weight"]
                        mhdr = read_header(mshard)
                        mw = mhdr.entry(f"{mbase}.weight")
                        ms = mhdr.entry(f"{mbase}.scales")
                        mb = mhdr.entry(f"{mbase}.biases")
                        self.assertEqual(len(mw.shape), 3)
                        self.assertEqual(mw.shape[0], 2)
                        mdeq = dequantize_block_stdlib(
                            read_payload(mshard, mhdr, mw),
                            read_payload(mshard, mhdr, ms),
                            read_payload(mshard, mhdr, mb),
                            (mw.shape[0] * mw.shape[1], ms.shape[2] * 64),
                            group_size=64,
                            bits=base_bits,
                        )
                        merr = max(abs(a - b) for a, b in zip(mdeq, truth[f"{mbase}.weight"]))
                        self.assertLessEqual(merr, 0.15, f"{preset} {proj} error {merr}")

                    # Verify streaming per-head PLE tables (11 and 13 rows) dequantize accurately!
                    for h_idx, expected_rows in ((0, 11), (1, 13)):
                        pbase = f"model.layers.1.ple.ple_embedding.ngram_embedding.{h_idx}"
                        pshard = out / wmap[f"{pbase}.weight"]
                        phdr = read_header(pshard)
                        pw = phdr.entry(f"{pbase}.weight")
                        ps = phdr.entry(f"{pbase}.scales")
                        pb = phdr.entry(f"{pbase}.biases")
                        self.assertEqual(pw.shape[0], expected_rows)
                        pdeq = dequantize_block_stdlib(
                            read_payload(pshard, phdr, pw),
                            read_payload(pshard, phdr, ps),
                            read_payload(pshard, phdr, pb),
                            (expected_rows, 128),
                            group_size=64,
                            bits=base_bits,
                        )
                        perr = max(abs(a - b) for a, b in zip(pdeq, truth[f"{pbase}.weight"]))
                        self.assertLessEqual(perr, 0.12, f"{preset} PLE head {h_idx} error {perr}")

                    # Verify profile.json records Qwen4 metadata & one_centered norms.
                    prof = json.loads((out / "profile.json").read_text(encoding="utf-8"))
                    self.assertEqual(prof["crate_path"], QWEN4_CRATE_PATH)
                    self.assertEqual(prof["norm_weight_centering"], "one_centered")
                    self.assertEqual(prof["one_time_transforms"], [])
                    self.assertEqual(prof["text_config"]["linear_attention_layers"], 2)
                    self.assertEqual(prof["text_config"]["full_attention_layers"], 1)

    def test_already_one_centered_mlx_source_does_not_double_add_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, truth = _build_mini_qwen4_checkpoint(
                Path(tmp) / "src_mlx", already_mlx_layout=True, include_mtp=False
            )
            out = Path(tmp) / "out_mlx"
            convert_model(src, out, preset="q4-dynamic", quantize_backend="stdlib")
            self.assertEqual(validate_output(out), ())

            wmap = json.loads(
                (out / "model.safetensors.index.json").read_text(encoding="utf-8")
            )["weight_map"]
            nk = "model.layers.0.attn_hyper_connection.hc_norm.weight"
            shard = out / wmap[nk]
            hdr = read_header(shard)
            actual = _bf16_bytes_to_f32(read_payload(shard, hdr, hdr.entry(nk)))
            # Must equal original values WITHOUT adding +1.0 a second time.
            self.assertEqual(actual, truth[nk])

    def test_negative_controls_bad_ple_const_and_missing_block_inject_alias(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # 1. Checkpoint ngram_heads_vocab_sizes mismatch refused before writing output.
            bad_src, _ = _build_mini_qwen4_checkpoint(
                tmp_path / "src_bad_ple", bad_ple_sizes_const=True
            )
            with self.assertRaises(Qwen4ConvertError) as ctx:
                convert_model(
                    bad_src, tmp_path / "out_bad_ple", preset="q4", quantize_backend="stdlib"
                )
            self.assertIn("ngram_heads_vocab_sizes", str(ctx.exception))

            # 2. Removing block_inject_weight alias from config.json is caught by validate_output!
            good_src, _ = _build_mini_qwen4_checkpoint(tmp_path / "src_good")
            out = tmp_path / "out_good"
            convert_model(good_src, out, preset="q4-dynamic", quantize_backend="stdlib")
            self.assertEqual(validate_output(out), ())

            cfg_path = out / "config.json"
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            del cfg["quantization"]["model.layers.0.attn_hyper_connection.block_inject_weight"]
            cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
            findings = validate_output(out)
            self.assertTrue(
                any("block_inject_weight" in f.detail for f in findings),
                f"expected block_inject_weight alias finding, got: {findings}",
            )

    def test_tokenizer_compat_subdir_promoted_when_root_lacks_tokenizer_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src, _ = _build_mini_qwen4_checkpoint(tmp_path / "src_compat")
            # Mimic upstream Qwen/Qwen4-35B-A3B layout: root has tiktoken-only
            # tokenizer_config.json while standard HF tokenizer files live under tokenizer-compat/.
            (src / "tokenizer.json").unlink()
            (src / "chat_template.jinja").unlink()
            (src / "tokenizer_config.json").write_text(
                json.dumps({"tokenizer_class": "Qwen4Tokenizer", "auto_map": {"AutoTokenizer": ["tokenization_qwen4.Qwen4Tokenizer", None]}}),
                encoding="utf-8",
            )
            compat = src / "tokenizer-compat"
            compat.mkdir()
            (compat / "tokenizer.json").write_text('{"model": {}}', encoding="utf-8")
            (compat / "tokenizer_config.json").write_text(
                json.dumps({"tokenizer_class": "Qwen2Tokenizer"}), encoding="utf-8"
            )
            (compat / "chat_template.jinja").write_text("{{ bos_token }}", encoding="utf-8")
            (compat / "vocab.json").write_text('{"a": 0}', encoding="utf-8")
            (compat / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")

            out = tmp_path / "out_compat"
            convert_model(src, out, preset="q4-dynamic", quantize_backend="stdlib")
            self.assertEqual(validate_output(out), ())
            self.assertEqual((out / "tokenizer.json").read_text(encoding="utf-8"), '{"model": {}}')
            self.assertEqual((out / "chat_template.jinja").read_text(encoding="utf-8"), "{{ bos_token }}")
            self.assertEqual((out / "vocab.json").read_text(encoding="utf-8"), '{"a": 0}')
            self.assertEqual((out / "merges.txt").read_text(encoding="utf-8"), "#version: 0.2\n")
            out_tok_cfg = json.loads((out / "tokenizer_config.json").read_text(encoding="utf-8"))
            self.assertEqual(out_tok_cfg["tokenizer_class"], "Qwen2Tokenizer")
            self.assertNotIn("auto_map", out_tok_cfg)

    def test_tiktoken_only_qwen4_synthesizes_hf_tokenizer_and_copies_scripts(self):
        import base64
        import re

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src, _ = _build_mini_qwen4_checkpoint(tmp_path / "src_tiktoken")
            (src / "tokenizer.json").unlink()
            (src / "chat_template.jinja").unlink()

            # Build a synthetic tiktoken.model with:
            # - all 256 single bytes (ranks 0..255)
            # - standard 2-piece merges (ASCII, spaces, indentation, UTF-8 combining mark)
            # - a multi-piece unmerged CJK phrase ("中华人民共和国") whose intermediate
            #   binary splits do not exist at lower rank -> requires ignore_merges=True.
            entries: list[tuple[bytes, int]] = [(bytes([b]), b) for b in range(256)]
            next_rank = 256
            extra_tokens = [
                b"  ",
                b"    ",
                b"de",
                b"def",
                b" f",
                b"oo",
                b" foo",
                b"re",
                b"tu",
                b"rn",
                b"retu",
                b"return",
                b"ca",
                b"fe",
                b"cafe",
                b"\xcc\x81",  # UTF-8 for combining acute accent U+0301
                b"e\xcc\x81",  # e + combining acute accent
                b"cafe\xcc\x81",
                # Multi-piece unmerged CJK phrase (7 chars = 21 bytes, no intermediate merges).
                "中华人民共和国".encode("utf-8"),
                # Partial 2-byte UTF-8 + 3rd byte merge for another CJK word ("中" + "国").
                "中".encode("utf-8")[:2],
                "中".encode("utf-8"),
                "国".encode("utf-8")[:2],
                "国".encode("utf-8"),
                "中国".encode("utf-8"),
            ]
            for tok_bytes in extra_tokens:
                entries.append((tok_bytes, next_rank))
                next_rank += 1

            tiktoken_lines = [
                f"{base64.b64encode(raw).decode('ascii')} {rank}"
                for raw, rank in entries
            ]
            (src / "tiktoken.model").write_text(
                "\n".join(tiktoken_lines) + "\n", encoding="utf-8"
            )

            pretokenize_regex = (
                r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|"
                r"\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
            )
            raw_template = (
                "{%- for m in messages -%}"
                "{%- if m.role == 'assistant' -%}"
                "{%- generation -%}{{ m.content }}{% endgeneration %}"
                "{%- else -%}"
                "{{- m.content -}}"
                "{%- endif -%}"
                "{%- endfor -%}"
            )
            tok_cfg = {
                "tokenizer_class": "Qwen4Tokenizer",
                "auto_map": {
                    "AutoTokenizer": ["tokenization_qwen4.Qwen4Tokenizer", None]
                },
                "pretokenize_regex": pretokenize_regex,
                "chat_template": raw_template,
                "added_tokens_decoder": {
                    str(next_rank): {
                        "content": "<|endoftext|>",
                        "lstrip": False,
                        "normalized": False,
                        "rstrip": False,
                        "single_word": False,
                        "special": True,
                    },
                    str(next_rank + 1): {
                        "content": "<|im_start|>",
                        "lstrip": False,
                        "normalized": False,
                        "rstrip": False,
                        "single_word": False,
                        "special": True,
                    },
                    str(next_rank + 2): {
                        "content": "<think>",
                        "lstrip": False,
                        "normalized": False,
                        "rstrip": False,
                        "single_word": False,
                        "special": True,
                    },
                    str(next_rank + 3): {
                        "content": "<tool_call>",
                        "lstrip": False,
                        "normalized": False,
                        "rstrip": False,
                        "single_word": False,
                        "special": True,
                    },
                    str(next_rank + 4): {
                        "content": "<|audio_pad|>",
                        "lstrip": False,
                        "normalized": False,
                        "rstrip": False,
                        "single_word": False,
                        "special": True,
                    },
                },
            }
            (src / "tokenizer_config.json").write_text(
                json.dumps(tok_cfg, indent=2), encoding="utf-8"
            )

            py_scripts = (
                "tokenization_qwen4.py",
                "encoding_qwen4.py",
                "processing_qwen4.py",
                "qwen4_detector.py",
            )
            for script_name in py_scripts:
                (src / script_name).write_text(f"# {script_name}\n", encoding="utf-8")

            out = tmp_path / "out_synth"
            summary = convert_model(
                src, out, preset="q4-dynamic", quantize_backend="stdlib"
            )
            self.assertEqual(validate_output(out), ())

            # Verify tiktoken.model + all 4 Python scripts are preserved in <out>.
            self.assertTrue((out / "tiktoken.model").is_file())
            for script_name in py_scripts:
                self.assertTrue((out / script_name).is_file(), f"missing {script_name}")
            self.assertIn("tokenizer.json", summary["runtime_files"])
            self.assertIn("chat_template.jinja", summary["runtime_files"])

            # Verify tokenizer_config.json has auto_map stripped & TokenizersBackend set.
            out_tok_cfg = json.loads(
                (out / "tokenizer_config.json").read_text(encoding="utf-8")
            )
            self.assertNotIn("auto_map", out_tok_cfg)
            self.assertEqual(out_tok_cfg["tokenizer_class"], "TokenizersBackend")

            # Verify chat_template.jinja exists with {% generation %} tags stripped.
            jinja_text = (out / "chat_template.jinja").read_text(encoding="utf-8")
            self.assertNotIn("generation", jinja_text)
            self.assertIn("{{ m.content }}", jinja_text)

            # Verify whitespace-trimming semantics on {%- generation -%} tags.
            from convert.convert.models.qwen4 import (
                _bytes_to_unicode,
                _reconstruct_bpe_merges,
                strip_jinja_generation_tags,
            )

            self.assertEqual(
                strip_jinja_generation_tags("A  {%- generation -%}  B"),
                "AB",
            )
            self.assertEqual(
                strip_jinja_generation_tags("A  {% generation %}  B"),
                "A    B",
            )

            # Regression test: non-monotone BPE rank where a binary sub-piece has
            # higher rank than the merged token (matches 31 real Qwen4 merges such
            # as "人力资源" rank 99655 -> "人力" 108583 + "资源" 96852).
            nm_entries = [(bytes([b]), b) for b in range(256)]
            p_a = "人".encode("utf-8")
            p_b = "力".encode("utf-8")
            p_c = "资".encode("utf-8")
            p_d = "源".encode("utf-8")
            # Ensure multi-byte UTF-8 chars themselves build cleanly from 2-byte prefixes
            nm_entries.append((p_a[:2], 256))
            nm_entries.append((p_a, 257))
            nm_entries.append((p_b[:2], 258))
            nm_entries.append((p_b, 259))
            nm_entries.append((p_c[:2], 260))
            nm_entries.append((p_c, 261))
            nm_entries.append((p_d[:2], 262))
            nm_entries.append((p_d, 263))
            nm_entries.append((p_c + p_d, 300))          # "资源" rank 300
            nm_entries.append((p_a + p_b + p_c + p_d, 350))  # "人力资源" rank 350 (< 400!)
            nm_entries.append((p_a + p_b, 400))          # "人力" rank 400 (> 350!)
            nm_entries.sort(key=lambda item: item[1])
            b2u_tuple = _bytes_to_unicode()
            nm_merges = _reconstruct_bpe_merges(nm_entries, b2u_tuple)
            left_bl = "".join(b2u_tuple[b] for b in (p_a + p_b))
            right_bl = "".join(b2u_tuple[b] for b in (p_c + p_d))
            self.assertIn([left_bl, right_bl], nm_merges)

            # Verify synthesized tokenizer.json structure.
            tok_doc = json.loads((out / "tokenizer.json").read_text(encoding="utf-8"))
            self.assertIsNone(tok_doc["normalizer"])
            self.assertEqual(tok_doc["pre_tokenizer"]["type"], "Sequence")
            pre_steps = tok_doc["pre_tokenizer"]["pretokenizers"]
            self.assertEqual(len(pre_steps), 2)
            self.assertEqual(pre_steps[0]["type"], "Split")
            self.assertEqual(pre_steps[0]["pattern"], {"Regex": pretokenize_regex})
            self.assertEqual(pre_steps[0]["behavior"], "Isolated")
            self.assertIs(pre_steps[0]["invert"], False)
            self.assertEqual(
                pre_steps[1],
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": False,
                    "use_regex": False,
                },
            )
            self.assertEqual(tok_doc["post_processor"], pre_steps[1])
            self.assertEqual(tok_doc["decoder"], pre_steps[1])

            model_sec = tok_doc["model"]
            self.assertEqual(model_sec["type"], "BPE")
            self.assertIs(model_sec["ignore_merges"], True)
            self.assertEqual(len(model_sec["vocab"]), len(entries))
            self.assertEqual(len(tok_doc["added_tokens"]), 5)

            # Build byte_to_unicode matching GPT-2 ByteLevel.
            direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
            b2u: dict[int, str] = {}
            extra_cp = 0
            for b in range(256):
                if b in direct:
                    b2u[b] = chr(b)
                else:
                    b2u[b] = chr(256 + extra_cp)
                    extra_cp += 1
            u2b = {ch: b for b, ch in b2u.items()}

            # Unmerged 7-char CJK phrase MUST be in vocab and MUST NOT be in merges.
            cjk_phrase = "中华人民共和国"
            cjk_b2u = "".join(b2u[b] for b in cjk_phrase.encode("utf-8"))
            self.assertIn(cjk_b2u, model_sec["vocab"])
            merged_products = {a + b for a, b in model_sec["merges"]}
            self.assertNotIn(cjk_b2u, merged_products)

            # Merges must be in strictly ascending rank order of their product token.
            vocab = model_sec["vocab"]
            merge_product_ranks = [vocab[a + b] for a, b in model_sec["merges"]]
            self.assertEqual(merge_product_ranks, sorted(merge_product_ranks))

            # Verify exact token-ID round-trip parity between Tiktoken BPE and
            # synthesized tokenizer.json BPE (honoring ignore_merges=True).
            tiktoken_enc = {raw: rank for raw, rank in entries}
            special_map = {
                t["content"]: t["id"] for t in tok_doc["added_tokens"]
            }
            id_to_special = {v: k for k, v in special_map.items()}
            hf_ranks = {(a, b): idx for idx, (a, b) in enumerate(model_sec["merges"])}
            hf_id_to_piece = {idx: piece for piece, idx in vocab.items()}

            special_re = re.compile(
                "|".join(re.escape(s) for s in sorted(special_map, key=len, reverse=True))
            )

            def _split_pieces(chunk: str) -> list[str]:
                # Split on whitespace/word boundaries preserving combining marks (e\u0301).
                return [
                    m.group(0)
                    for m in re.finditer(
                        r"[^\s]+|\s+", chunk
                    )
                ]

            def _encode_tiktoken(text: str) -> list[int]:
                out_ids: list[int] = []
                pos = 0
                for m in special_re.finditer(text):
                    if m.start() > pos:
                        for piece in _split_pieces(text[pos : m.start()]):
                            raw = piece.encode("utf-8")
                            if raw in tiktoken_enc:
                                out_ids.append(tiktoken_enc[raw])
                            else:
                                parts = [bytes([b]) for b in raw]
                                while len(parts) >= 2:
                                    best_i, best_r = None, None
                                    for i in range(len(parts) - 1):
                                        r = tiktoken_enc.get(parts[i] + parts[i + 1])
                                        if r is not None and (best_r is None or r < best_r):
                                            best_i, best_r = i, r
                                    if best_i is None:
                                        break
                                    parts[best_i] = parts[best_i] + parts[best_i + 1]
                                    del parts[best_i + 1]
                                out_ids.extend(tiktoken_enc[p] for p in parts)
                    out_ids.append(special_map[m.group(0)])
                    pos = m.end()
                if pos < len(text):
                    for piece in _split_pieces(text[pos:]):
                        raw = piece.encode("utf-8")
                        if raw in tiktoken_enc:
                            out_ids.append(tiktoken_enc[raw])
                        else:
                            parts = [bytes([b]) for b in raw]
                            while len(parts) >= 2:
                                best_i, best_r = None, None
                                for i in range(len(parts) - 1):
                                    r = tiktoken_enc.get(parts[i] + parts[i + 1])
                                    if r is not None and (best_r is None or r < best_r):
                                        best_i, best_r = i, r
                                if best_i is None:
                                    break
                                parts[best_i] = parts[best_i] + parts[best_i + 1]
                                del parts[best_i + 1]
                            out_ids.extend(tiktoken_enc[p] for p in parts)
                return out_ids

            def _encode_hf_json(text: str) -> list[int]:
                out_ids: list[int] = []
                pos = 0
                for m in special_re.finditer(text):
                    if m.start() > pos:
                        for piece in _split_pieces(text[pos : m.start()]):
                            bl = "".join(b2u[b] for b in piece.encode("utf-8"))
                            if model_sec["ignore_merges"] and bl in vocab:
                                out_ids.append(vocab[bl])
                            else:
                                word = list(bl)
                                while len(word) >= 2:
                                    best_pair, best_r = None, None
                                    for i in range(len(word) - 1):
                                        pair = (word[i], word[i + 1])
                                        r = hf_ranks.get(pair)
                                        if r is not None and (best_r is None or r < best_r):
                                            best_pair, best_r = pair, r
                                    if best_pair is None:
                                        break
                                    a, b = best_pair
                                    nxt: list[str] = []
                                    i = 0
                                    while i < len(word):
                                        if i + 1 < len(word) and word[i] == a and word[i + 1] == b:
                                            nxt.append(a + b)
                                            i += 2
                                        else:
                                            nxt.append(word[i])
                                            i += 1
                                    word = nxt
                                out_ids.extend(vocab[sym] for sym in word)
                    out_ids.append(special_map[m.group(0)])
                    pos = m.end()
                if pos < len(text):
                    for piece in _split_pieces(text[pos:]):
                        bl = "".join(b2u[b] for b in piece.encode("utf-8"))
                        if model_sec["ignore_merges"] and bl in vocab:
                            out_ids.append(vocab[bl])
                        else:
                            word = list(bl)
                            while len(word) >= 2:
                                best_pair, best_r = None, None
                                for i in range(len(word) - 1):
                                    pair = (word[i], word[i + 1])
                                    r = hf_ranks.get(pair)
                                    if r is not None and (best_r is None or r < best_r):
                                        best_pair, best_r = pair, r
                                if best_pair is None:
                                    break
                                a, b = best_pair
                                nxt = []
                                i = 0
                                while i < len(word):
                                    if i + 1 < len(word) and word[i] == a and word[i + 1] == b:
                                        nxt.append(a + b)
                                        i += 2
                                    else:
                                        nxt.append(word[i])
                                        i += 1
                                word = nxt
                            out_ids.extend(vocab[sym] for sym in word)
                return out_ids

            def _decode_hf_json(ids: list[int]) -> str:
                buf = bytearray()
                for tid in ids:
                    if tid in id_to_special:
                        buf.extend(id_to_special[tid].encode("utf-8"))
                    else:
                        buf.extend(u2b[ch] for ch in hf_id_to_piece[tid])
                return buf.decode("utf-8")

            test_cases = (
                "    def foo():\n        return 1",
                "<|im_start|>user\n<think>cafe\u0301</think><tool_call>foo</tool_call><|audio_pad|>",
                "中华人民共和国 中国",
                "cafe\u0301 e\u0301 return",
            )
            for sample in test_cases:
                with self.subTest(sample=sample):
                    tt_ids = _encode_tiktoken(sample)
                    hf_ids = _encode_hf_json(sample)
                    self.assertEqual(hf_ids, tt_ids)
                    self.assertEqual(_decode_hf_json(hf_ids), sample)

    def test_qwen4_preserve_sensitive_tiers_and_block_inject_false_alias_mirroring(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src, _ = _build_mini_qwen4_checkpoint(tmp_path / "src_ps")

            for tier in ("gates", "sensitive", "trunk", "non-expert"):
                with self.subTest(tier=tier):
                    out = tmp_path / f"out_{tier}"
                    summary = convert_model(
                        src,
                        out,
                        preset="q4-dynamic",
                        preserve_sensitive=tier,
                        quantize_backend="stdlib",
                    )
                    self.assertEqual(validate_output(out), ())
                    self.assertEqual(summary.get("preserve_sensitive"), tier)

                    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
                    q_cfg = cfg["quantization"]
                    prof = json.loads((out / "profile.json").read_text(encoding="utf-8"))
                    readme = (out / "README.md").read_text(encoding="utf-8")
                    self.assertEqual(prof.get("preserve_sensitive"), tier)
                    self.assertIn(tier, readme)

                    # Gates always BF16 across all 4 tiers.
                    self.assertIs(q_cfg["model.embed_tokens"], False)
                    self.assertIs(q_cfg["model.layers.0.linear_attn.in_proj_a"], False)
                    self.assertIs(q_cfg["model.layers.0.linear_attn.in_proj_b"], False)
                    self.assertIs(q_cfg["model.layers.2.self_attn.indexer.index_qk_proj"], False)
                    self.assertIs(q_cfg["model.layers.0.mlp.shared_expert_gate"], False)

                    # Routed experts & PLE tables stay quantized (not false) in all tiers.
                    self.assertNotIn("model.layers.0.mlp.switch_mlp.gate_proj", q_cfg)
                    self.assertNotIn("model.layers.1.ple.ple_embedding.ngram_embedding.0", q_cfg)

                    if tier in ("sensitive", "non-expert"):
                        self.assertIs(q_cfg["lm_head"], False)
                        self.assertIs(
                            q_cfg["model.layers.0.attn_hyper_connection.input_mix_weight_down"],
                            False,
                        )
                        self.assertIs(
                            q_cfg["model.layers.0.attn_hyper_connection.block_inject_weight"],
                            False,
                        )
                        self.assertIs(
                            q_cfg["model.layers.0.mlp_hyper_connection.block_inject_weight"],
                            False,
                        )
                    else:
                        self.assertEqual(q_cfg["lm_head"], {"bits": 8, "group_size": 64})
                        self.assertEqual(
                            q_cfg["model.layers.0.attn_hyper_connection.block_inject_weight"],
                            {"bits": 8, "group_size": 64},
                        )

                    if tier in ("trunk", "non-expert"):
                        self.assertIs(q_cfg["model.layers.0.linear_attn.in_proj_qkv"], False)
                        self.assertIs(q_cfg["model.layers.2.self_attn.q_proj"], False)
                        self.assertIs(q_cfg["model.layers.0.mlp.shared_expert.gate_proj"], False)
                        self.assertIs(q_cfg["model.layers.1.ple.key_proj"], False)
                        self.assertIs(q_cfg["model.layers.1.ple.value_proj"], False)
                    else:
                        self.assertEqual(
                            q_cfg["model.layers.2.self_attn.q_proj"],
                            {"bits": 6, "group_size": 64},
                        )

    def test_tiktoken_only_qwen4_writes_default_chat_template_fallback(self):
        import base64

        tiktoken_lines = [
            f"{base64.b64encode(bytes([b])).decode('ascii')} {b}"
            for b in range(256)
        ]

        for case in ("absent", "empty"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                src, _ = _build_mini_qwen4_checkpoint(tmp_path / "src_fallback")
                (src / "tokenizer.json").unlink()
                if case == "absent":
                    (src / "chat_template.jinja").unlink()
                else:
                    (src / "chat_template.jinja").write_text("   \n", encoding="utf-8")

                (src / "tiktoken.model").write_text(
                    "\n".join(tiktoken_lines) + "\n", encoding="utf-8"
                )
                tok_cfg = {
                    "tokenizer_class": "Qwen4Tokenizer",
                    "auto_map": {
                        "AutoTokenizer": ["tokenization_qwen4.Qwen4Tokenizer", None]
                    },
                }
                if case == "empty":
                    tok_cfg["chat_template"] = "  "
                (src / "tokenizer_config.json").write_text(
                    json.dumps(tok_cfg, indent=2), encoding="utf-8"
                )

                out = tmp_path / "out_fallback"
                summary = convert_model(
                    src, out, preset="q4-dynamic", quantize_backend="stdlib"
                )
                self.assertEqual(validate_output(out), ())
                self.assertIn("tokenizer.json", summary["runtime_files"])
                self.assertIn("chat_template.jinja", summary["runtime_files"])

                jinja_path = out / "chat_template.jinja"
                self.assertTrue(jinja_path.is_file())
                jinja_text = jinja_path.read_text(encoding="utf-8")
                self.assertEqual(jinja_text, DEFAULT_QWEN4_CHAT_TEMPLATE + "\n")
                self.assertIn("reasoning_effort", jinja_text)
                self.assertNotIn("{% generation", jinja_text)
                self.assertNotIn("{%- generation", jinja_text)

                out_tok_cfg = json.loads(
                    (out / "tokenizer_config.json").read_text(encoding="utf-8")
                )
                self.assertNotIn("auto_map", out_tok_cfg)
                self.assertNotIn("chat_template", out_tok_cfg)
                self.assertEqual(out_tok_cfg["tokenizer_class"], "TokenizersBackend")

    def test_tiktoken_only_qwen4_preserves_existing_chat_template(self):
        import base64

        tiktoken_lines = [
            f"{base64.b64encode(bytes([b])).decode('ascii')} {b}"
            for b in range(256)
        ]

        # 1. Existing non-empty chat_template.jinja is preserved (not overwritten).
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src, _ = _build_mini_qwen4_checkpoint(tmp_path / "src_jinja")
            (src / "tokenizer.json").unlink()
            (src / "tiktoken.model").write_text(
                "\n".join(tiktoken_lines) + "\n", encoding="utf-8"
            )
            (src / "chat_template.jinja").write_text(
                "{%- generation -%}{{ custom_tpl }}{% endgeneration %}",
                encoding="utf-8",
            )
            (src / "tokenizer_config.json").write_text(
                json.dumps(
                    {
                        "tokenizer_class": "Qwen4Tokenizer",
                        "auto_map": {
                            "AutoTokenizer": ["tokenization_qwen4.Qwen4Tokenizer", None]
                        },
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            out = tmp_path / "out_jinja"
            convert_model(src, out, preset="q4-dynamic", quantize_backend="stdlib")
            self.assertEqual(validate_output(out), ())
            jinja_text = (out / "chat_template.jinja").read_text(encoding="utf-8")
            self.assertEqual(jinja_text, "{{ custom_tpl }}")
            self.assertNotEqual(jinja_text, DEFAULT_QWEN4_CHAT_TEMPLATE + "\n")
            out_tok_cfg = json.loads(
                (out / "tokenizer_config.json").read_text(encoding="utf-8")
            )
            self.assertNotIn("auto_map", out_tok_cfg)

        # 2. Existing non-empty tokenizer_config.json["chat_template"] is preserved.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src, _ = _build_mini_qwen4_checkpoint(tmp_path / "src_cfg_tpl")
            (src / "tokenizer.json").unlink()
            (src / "chat_template.jinja").unlink()
            (src / "tiktoken.model").write_text(
                "\n".join(tiktoken_lines) + "\n", encoding="utf-8"
            )
            (src / "tokenizer_config.json").write_text(
                json.dumps(
                    {
                        "tokenizer_class": "Qwen4Tokenizer",
                        "auto_map": {
                            "AutoTokenizer": ["tokenization_qwen4.Qwen4Tokenizer", None]
                        },
                        "chat_template": "{%- generation -%}{{ cfg_tpl }}{% endgeneration %}",
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            out = tmp_path / "out_cfg_tpl"
            convert_model(src, out, preset="q4-dynamic", quantize_backend="stdlib")
            self.assertEqual(validate_output(out), ())
            jinja_text = (out / "chat_template.jinja").read_text(encoding="utf-8")
            self.assertEqual(jinja_text, "{{ cfg_tpl }}")
            out_tok_cfg = json.loads(
                (out / "tokenizer_config.json").read_text(encoding="utf-8")
            )
            self.assertEqual(out_tok_cfg["chat_template"], "{{ cfg_tpl }}")
            self.assertNotIn("auto_map", out_tok_cfg)

    def test_default_qwen4_chat_template_renders_xhigh_reasoning_effort(self):
        self.assertIn("reasoning_effort", DEFAULT_QWEN4_CHAT_TEMPLATE)
        self.assertNotIn("{% generation", DEFAULT_QWEN4_CHAT_TEMPLATE)
        self.assertNotIn("{%- generation", DEFAULT_QWEN4_CHAT_TEMPLATE)
        self.assertIn("Reasoning effort is set to ", DEFAULT_QWEN4_CHAT_TEMPLATE)
        self.assertIn(r"<|im_start|>assistant\n", DEFAULT_QWEN4_CHAT_TEMPLATE)
        self.assertIn("<think>", DEFAULT_QWEN4_CHAT_TEMPLATE)

        try:
            import jinja2
        except ImportError:
            jinja2 = None

        if jinja2 is None:
            return

        env = jinja2.Environment()

        def _raise_exception(message: str) -> None:
            raise jinja2.TemplateRuntimeError(message)

        env.globals["raise_exception"] = _raise_exception
        template = env.from_string(DEFAULT_QWEN4_CHAT_TEMPLATE)

        rendered = template.render(
            messages=[{"role": "user", "content": "What is 2+2?"}],
            reasoning_effort="xhigh",
            add_generation_prompt=True,
        )
        self.assertEqual(
            rendered,
            "<|im_start|>system\nReasoning effort is set to xhigh.<|im_end|>\n"
            "<|im_start|>user\nWhat is 2+2?<|im_end|>\n"
            "<|im_start|>assistant\n<think>",
        )

        rendered_off = template.render(
            messages=[{"role": "user", "content": "What is 2+2?"}],
            reasoning_effort="off",
            add_generation_prompt=True,
        )
        self.assertEqual(
            rendered_off,
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
            "<|im_start|>user\nWhat is 2+2?<|im_end|>\n"
            "<|im_start|>assistant\n<think></think>",
        )

    def test_tokenizer_compat_and_existing_tokenizer_strip_generation_tags(self):
        # 1. tokenizer-compat/ with {%- generation -%} / {%- endgeneration -%}
        #    (matching ukisai/Swift-Qwen4-35B-A3B), preserving reasoning_effort and
        #    preserve_thinking while stripping tags from both chat_template.jinja
        #    and tokenizer_config.json["chat_template"].
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src, _ = _build_mini_qwen4_checkpoint(tmp_path / "src_compat_gen")
            (src / "tokenizer.json").unlink()
            (src / "chat_template.jinja").unlink()
            (src / "tokenizer_config.json").write_text(
                json.dumps(
                    {
                        "tokenizer_class": "Qwen4Tokenizer",
                        "auto_map": {
                            "AutoTokenizer": ["tokenization_qwen4.Qwen4Tokenizer", None]
                        },
                    }
                ),
                encoding="utf-8",
            )
            compat = src / "tokenizer-compat"
            compat.mkdir()
            (compat / "tokenizer.json").write_text('{"model": {}}', encoding="utf-8")
            swift_template = (
                "{%- set effort = reasoning_effort | default('high') -%}"
                "{%- set preserve_thinking = preserve_thinking | default(true) -%}"
                "{%- for message in messages -%}"
                "{%- if message.role == 'assistant' -%}"
                "{%- generation -%}{{ message.content }}{%- endgeneration -%}"
                "{%- else -%}"
                "{{ message.content }}"
                "{%- endif -%}"
                "{%- endfor -%}"
            )
            (compat / "chat_template.jinja").write_text(
                swift_template, encoding="utf-8"
            )
            (compat / "tokenizer_config.json").write_text(
                json.dumps(
                    {
                        "tokenizer_class": "Qwen2Tokenizer",
                        "chat_template": swift_template,
                    }
                ),
                encoding="utf-8",
            )

            out = tmp_path / "out_compat_gen"
            convert_model(src, out, preset="q4-dynamic", quantize_backend="stdlib")
            self.assertEqual(validate_output(out), ())

            out_jinja = (out / "chat_template.jinja").read_text(encoding="utf-8")
            self.assertNotIn("generation", out_jinja)
            self.assertIn("reasoning_effort", out_jinja)
            self.assertIn("preserve_thinking", out_jinja)
            self.assertIn("{{ message.content }}", out_jinja)

            out_tok_cfg = json.loads(
                (out / "tokenizer_config.json").read_text(encoding="utf-8")
            )
            self.assertEqual(out_tok_cfg["tokenizer_class"], "Qwen2Tokenizer")
            self.assertNotIn("generation", out_tok_cfg["chat_template"])
            self.assertIn("reasoning_effort", out_tok_cfg["chat_template"])
            self.assertIn("preserve_thinking", out_tok_cfg["chat_template"])

        # 2. Root tokenizer.json present with list-of-dicts chat_template and
        #    chat_template.jinja containing {% generation %} tags.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src, _ = _build_mini_qwen4_checkpoint(tmp_path / "src_list_tpl")
            (src / "chat_template.jinja").write_text(
                "{% generation %}{{ messages[0].content }}{% endgeneration %}",
                encoding="utf-8",
            )
            (src / "tokenizer_config.json").write_text(
                json.dumps(
                    {
                        "tokenizer_class": "Qwen2Tokenizer",
                        "chat_template": [
                            {
                                "name": "default",
                                "template": "{%- generation -%}{{ bos_token }}{%- endgeneration -%}",
                            },
                            {
                                "name": "tool_use",
                                "template": "{{ bos_token }}{{ tools }}",
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )

            out = tmp_path / "out_list_tpl"
            convert_model(src, out, preset="q4-dynamic", quantize_backend="stdlib")
            self.assertEqual(validate_output(out), ())
            self.assertEqual(
                (out / "chat_template.jinja").read_text(encoding="utf-8"),
                "{{ messages[0].content }}",
            )
            out_tok_cfg = json.loads(
                (out / "tokenizer_config.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                out_tok_cfg["chat_template"],
                [
                    {"name": "default", "template": "{{ bos_token }}"},
                    {"name": "tool_use", "template": "{{ bos_token }}{{ tools }}"},
                ],
            )

        # 3. Non-generation templates (both chat_template.jinja and
        #    tokenizer_config.json string & list-of-dicts) remain byte-identical.
        for tpl_value in (
            "{{ bos_token }}",
            [{"name": "default", "template": "{{ bos_token }}"}],
        ):
            with self.subTest(tpl_value=tpl_value), tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                src, _ = _build_mini_qwen4_checkpoint(tmp_path / "src_clean_tpl")
                clean_jinja_bytes = b"{{- bos_token -}}\r\n{{ content }}\r\n"
                (src / "chat_template.jinja").write_bytes(clean_jinja_bytes)
                # Deliberately use 4-space indentation to assert byte-for-byte preservation.
                clean_cfg_bytes = (
                    json.dumps(
                        {
                            "tokenizer_class": "Qwen2Tokenizer",
                            "chat_template": tpl_value,
                        },
                        indent=4,
                    )
                    + "\n"
                ).encode("utf-8")
                (src / "tokenizer_config.json").write_bytes(clean_cfg_bytes)

                out = tmp_path / "out_clean_tpl"
                convert_model(src, out, preset="q4-dynamic", quantize_backend="stdlib")
                self.assertEqual(validate_output(out), ())
                self.assertEqual(
                    (out / "chat_template.jinja").read_bytes(), clean_jinja_bytes
                )
                self.assertEqual(
                    (out / "tokenizer_config.json").read_bytes(), clean_cfg_bytes
                )

    def test_nonstandard_extra_shard_name_in_index_converts_and_validates(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src, _ = _build_mini_qwen4_checkpoint(tmp_path / "src_extra_shard")
            rename_map = {
                "model-00001-of-00003.safetensors": "model-00001-of-00002.safetensors",
                "model-00002-of-00003.safetensors": "model-00011-weights.safetensors",
                "model-00003-of-00003.safetensors": "model-00002-of-00002.safetensors",
            }
            for old_name, new_name in rename_map.items():
                (src / old_name).rename(src / new_name)

            idx_path = src / "model.safetensors.index.json"
            idx_doc = json.loads(idx_path.read_text(encoding="utf-8"))
            idx_doc["weight_map"] = {
                k: rename_map[v] for k, v in idx_doc["weight_map"].items()
            }
            idx_path.write_text(json.dumps(idx_doc, indent=2), encoding="utf-8")

            out = tmp_path / "out_extra_shard"
            convert_model(src, out, preset="q4-dynamic", quantize_backend="stdlib")
            self.assertEqual(validate_output(out), ())

            out_idx = json.loads(
                (out / "model.safetensors.index.json").read_text(encoding="utf-8")
            )
            emitted_shards = set(out_idx["weight_map"].values())
            self.assertIn("model-00001-of-00002-mixed-g64.safetensors", emitted_shards)
            self.assertIn("model-00011-weights-mixed-g64.safetensors", emitted_shards)
            self.assertTrue(
                (out / "model-00011-weights-mixed-g64.safetensors").is_file()
            )


if __name__ == "__main__":
    unittest.main()
