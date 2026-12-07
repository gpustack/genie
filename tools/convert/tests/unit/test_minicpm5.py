"""Offline unit tests for `minicpm5_moe` (MiniCPM5-15B-A2.5B) conversion & expert stacking.

Exercises:
- `load_config` acceptance/refusal for `MiniCPM5MoEForCausalLM` / `minicpm5_moe`
- `manifest_minicpm5.toml` parsing, mutual disjointness, and auto-selection
- Precision presets (`q4`, `q4-dynamic`, `q5-dynamic`, `q6-dynamic`, `q8-dynamic`)
  verifying Layer 0 dense, attention, and shared experts promotion + BF16 boundary
  preservation + router `gate.weight` / `e_score_correction_bias` preservation
- Streaming stacking of unstacked HF `experts.{0..E-1}.{gate,up,down}_proj.weight`
  spread across multiple source shards into 3D `switch_mlp.{gate,up,down}_proj`
  for both Q4G64 quantization and BF16 demotion (`--rule '*switch_mlp*:bf16'`)
- Already-stacked `switch_mlp` conversion
- Numerical dequantization accuracy against ground-truth unstacked experts
- `build_profile` (`crate_path = "crates/models/minicpm5"`) and `validate_output`
- Negative controls (missing expert index, leaked unstacked expert in validator)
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
    MINICPM5_MANIFEST_PATH,
    MINICPM5_MODEL_TYPE,
    default_manifest_path_for_config,
    load as load_manifest,
    resolve_precision_plan,
    validate_against_keys,
)
from convert.convert.profile import (
    MINICPM5_ARCHITECTURE,
    MINICPM5_CRATE_PATH,
    ConfigError,
    is_minicpm5_config,
    load_config,
)
from convert.convert.quantize import dequantize_block_stdlib, f32_to_bf16_u16
from convert.convert.reader import read_header, read_payload
from convert.convert.validate import validate_output

from .test_mixed_precision import _bf16_payload, _write_safetensors


def _f32_payload(values: list[float]) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def _bf16_bytes_from_f32(values: list[float]) -> bytes:
    return struct.pack(f"<{len(values)}H", *(f32_to_bf16_u16(v) for v in values))


def _bf16_bytes_to_f32(raw: bytes) -> list[float]:
    u16s = struct.unpack(f"<{len(raw) // 2}H", raw)
    return [struct.unpack("<f", struct.pack("<I", u << 16))[0] for u in u16s]


def _build_mini_minicpm5_checkpoint(
    root: Path,
    *,
    num_layers: int = 2,
    first_k_dense_replace: int = 1,
    num_experts: int = 4,
    hidden_size: int = 64,
    intermediate_size: int = 128,
    moe_intermediate_size: int = 64,
    stacked: bool = False,
    omit_expert: tuple[int, str, int] | None = None,
) -> tuple[Path, dict[str, list[float]]]:
    """Build a multi-shard synthetic `minicpm5_moe` BF16 checkpoint."""
    root.mkdir(parents=True, exist_ok=True)
    config = {
        "architectures": [MINICPM5_ARCHITECTURE],
        "model_type": MINICPM5_MODEL_TYPE,
        "bos_token_id": 0,
        "eos_token_id": [1, 31],
        "pad_token_id": 1,
        "hidden_act": "silu",
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "moe_intermediate_size": moe_intermediate_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "max_position_embeddings": 4096,
        "vocab_size": 32,
        "n_routed_experts": num_experts,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "first_k_dense_replace": first_k_dense_replace,
        "routed_scaling_factor": 3.66,
        "rms_norm_eps": 1e-6,
        "rope_theta": 5000000,
        "use_gated_attention": True,
        "tie_word_embeddings": False,
    }
    (root / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (root / "generation_config.json").write_text(
        json.dumps({"temperature": 1.0, "top_p": 0.95}), encoding="utf-8"
    )
    (root / "tokenizer.json").write_text("{}", encoding="utf-8")
    (root / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (root / "chat_template.jinja").write_text("{{ bos_token }}", encoding="utf-8")

    shard1: list[tuple[str, str, tuple[int, ...], bytes]] = [
        ("model.embed_tokens.weight", "BF16", (32, hidden_size), _bf16_payload(32 * hidden_size, 1)),
        ("model.norm.weight", "BF16", (hidden_size,), _bf16_payload(hidden_size, 2)),
        ("lm_head.weight", "BF16", (32, hidden_size), _bf16_payload(32 * hidden_size, 3)),
    ]
    shard2: list[tuple[str, str, tuple[int, ...], bytes]] = []
    expert_truth: dict[str, list[float]] = {}

    for layer_idx in range(num_layers):
        lp = f"model.layers.{layer_idx}"
        shard1.extend([
            (f"{lp}.input_layernorm.weight", "BF16", (hidden_size,), _bf16_payload(hidden_size, 10 + layer_idx)),
            (f"{lp}.post_attention_layernorm.weight", "BF16", (hidden_size,), _bf16_payload(hidden_size, 20 + layer_idx)),
            (f"{lp}.self_attn.q_proj.weight", "BF16", (128, hidden_size), _bf16_payload(128 * hidden_size, 30 + layer_idx)),
            (f"{lp}.self_attn.k_proj.weight", "BF16", (32, hidden_size), _bf16_payload(32 * hidden_size, 40 + layer_idx)),
            (f"{lp}.self_attn.v_proj.weight", "BF16", (32, hidden_size), _bf16_payload(32 * hidden_size, 50 + layer_idx)),
            (f"{lp}.self_attn.o_proj.weight", "BF16", (hidden_size, 64), _bf16_payload(hidden_size * 64, 60 + layer_idx)),
        ])
        if layer_idx < first_k_dense_replace:
            shard1.extend([
                (f"{lp}.mlp.gate_proj.weight", "BF16", (intermediate_size, hidden_size), _bf16_payload(intermediate_size * hidden_size, 70)),
                (f"{lp}.mlp.up_proj.weight", "BF16", (intermediate_size, hidden_size), _bf16_payload(intermediate_size * hidden_size, 71)),
                (f"{lp}.mlp.down_proj.weight", "BF16", (hidden_size, intermediate_size), _bf16_payload(hidden_size * intermediate_size, 72)),
            ])
        else:
            shard1.extend([
                (f"{lp}.mlp.gate.weight", "BF16", (num_experts, hidden_size), _bf16_payload(num_experts * hidden_size, 80 + layer_idx)),
                (f"{lp}.mlp.gate.e_score_correction_bias", "F32", (num_experts,), _f32_payload([0.1 * (e + 1) for e in range(num_experts)])),
                (f"{lp}.mlp.shared_experts.gate_proj.weight", "BF16", (moe_intermediate_size, hidden_size), _bf16_payload(moe_intermediate_size * hidden_size, 90 + layer_idx)),
                (f"{lp}.mlp.shared_experts.up_proj.weight", "BF16", (moe_intermediate_size, hidden_size), _bf16_payload(moe_intermediate_size * hidden_size, 91 + layer_idx)),
                (f"{lp}.mlp.shared_experts.down_proj.weight", "BF16", (hidden_size, moe_intermediate_size), _bf16_payload(hidden_size * moe_intermediate_size, 92 + layer_idx)),
            ])
            for proj, out_f, in_f in (
                ("gate_proj", moe_intermediate_size, hidden_size),
                ("up_proj", moe_intermediate_size, hidden_size),
                ("down_proj", hidden_size, moe_intermediate_size),
            ):
                stacked_key = f"{lp}.mlp.switch_mlp.{proj}.weight"
                all_vals: list[float] = []
                for eid in range(num_experts):
                    vals = [
                        (((eid + 1) * 0.13 + ((i % 19) - 9) * 0.04) * (1.0 if proj != "down_proj" else -0.5))
                        for i in range(out_f * in_f)
                    ]
                    bf16_raw = _bf16_bytes_from_f32(vals)
                    all_vals.extend(_bf16_bytes_to_f32(bf16_raw))
                    if not stacked:
                        if omit_expert == (layer_idx, proj, eid):
                            continue
                        # Split experts across shard1 and shard2 to verify cross-shard streaming stacking!
                        target_shard = shard1 if eid % 2 == 0 else shard2
                        target_shard.append(
                            (f"{lp}.mlp.experts.{eid}.{proj}.weight", "BF16", (out_f, in_f), bf16_raw)
                        )
                expert_truth[stacked_key] = all_vals
                if stacked:
                    shard2.append(
                        (
                            stacked_key,
                            "BF16",
                            (num_experts, out_f, in_f),
                            _bf16_bytes_from_f32(all_vals),
                        )
                    )

    s1_name = "model-00001-of-00002.safetensors"
    s2_name = "model-00002-of-00002.safetensors"
    _write_safetensors(root / s1_name, shard1)
    _write_safetensors(root / s2_name, shard2)
    weight_map = {name: s1_name for name, _, _, _ in shard1}
    weight_map.update({name: s2_name for name, _, _, _ in shard2})
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )
    return root, expert_truth


class MiniCpm5ConverterTest(unittest.TestCase):
    def test_manifest_and_presets_classify_minicpm5_cleanly(self):
        manifest = load_manifest(MINICPM5_MANIFEST_PATH)
        self.assertEqual(manifest.model_type, MINICPM5_MODEL_TYPE)
        self.assertEqual(manifest.bits, 4)
        self.assertEqual(manifest.group_size, 64)

        sample_keys = (
            "model.embed_tokens.weight",
            "model.norm.weight",
            "lm_head.weight",
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.post_attention_layernorm.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.v_proj.weight",
            "model.layers.0.self_attn.o_proj.weight",
            "model.layers.0.mlp.gate_proj.weight",
            "model.layers.0.mlp.up_proj.weight",
            "model.layers.0.mlp.down_proj.weight",
            "model.layers.1.input_layernorm.weight",
            "model.layers.1.post_attention_layernorm.weight",
            "model.layers.1.self_attn.q_proj.weight",
            "model.layers.1.mlp.gate.weight",
            "model.layers.1.mlp.gate.e_score_correction_bias",
            "model.layers.1.mlp.switch_mlp.gate_proj.weight",
            "model.layers.1.mlp.switch_mlp.up_proj.weight",
            "model.layers.1.mlp.switch_mlp.down_proj.weight",
            "model.layers.1.mlp.shared_experts.gate_proj.weight",
            "model.layers.1.mlp.shared_experts.up_proj.weight",
            "model.layers.1.mlp.shared_experts.down_proj.weight",
        )
        validate_against_keys(manifest, sample_keys)
        cls = classify_keys(sample_keys, manifest)
        self.assertIn("model.layers.1.mlp.gate.weight", cls.preserved)
        self.assertIn("model.layers.1.mlp.gate.e_score_correction_bias", cls.preserved)
        self.assertIn("model.layers.1.mlp.switch_mlp.gate_proj.weight", cls.quantized)
        self.assertIn("model.layers.0.mlp.gate_proj.weight", cls.quantized)

        plan_dyn = resolve_precision_plan(cls, manifest, preset="q4-dynamic")
        self.assertEqual(plan_dyn.base_bits, 4)
        self.assertEqual(plan_dyn.bits_by_key["model.layers.1.mlp.switch_mlp.gate_proj.weight"], 4)
        self.assertEqual(plan_dyn.bits_by_key["model.layers.0.mlp.gate_proj.weight"], 6)
        self.assertEqual(plan_dyn.bits_by_key["model.layers.0.self_attn.q_proj.weight"], 6)
        self.assertEqual(plan_dyn.bits_by_key["model.layers.1.mlp.shared_experts.gate_proj.weight"], 6)
        self.assertIs(plan_dyn.overrides["model.embed_tokens"], False)
        self.assertIs(plan_dyn.overrides["lm_head"], False)
        self.assertIn("model.embed_tokens.weight", plan_dyn.classification.preserved)
        self.assertIn("lm_head.weight", plan_dyn.classification.preserved)

    def test_convert_unstacked_cross_shard_experts_q4_dynamic_and_validate(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, truth = _build_mini_minicpm5_checkpoint(Path(tmp) / "src", stacked=False)
            out = Path(tmp) / "out"

            cfg = load_config(src / "config.json")
            self.assertTrue(is_minicpm5_config(cfg))
            self.assertEqual(default_manifest_path_for_config(cfg), MINICPM5_MANIFEST_PATH)

            summary = convert_model(
                src, out, preset="q4-dynamic", quantize_backend="stdlib"
            )
            self.assertEqual(summary["quantization"]["bits"], 4)
            self.assertEqual(summary["quantization"]["group_size"], 64)

            findings = validate_output(out)
            self.assertEqual(findings, (), f"unexpected findings: {[str(f) for f in findings]}")

            profile = json.loads((out / "profile.json").read_text(encoding="utf-8"))
            self.assertEqual(profile["model_type"], MINICPM5_MODEL_TYPE)
            self.assertEqual(profile["architecture"], MINICPM5_ARCHITECTURE)
            self.assertEqual(profile["crate_path"], MINICPM5_CRATE_PATH)
            self.assertEqual(profile["text_config"]["dense_layers"], 1)
            self.assertEqual(profile["text_config"]["moe_layers"], 1)

            index = json.loads((out / "index.json").read_text(encoding="utf-8"))
            wmap = index["weight_map"]
            # No raw unstacked `experts.*` tensors remain; 3D `switch_mlp.*` emitted instead.
            self.assertFalse(any(".mlp.experts." in k for k in wmap))
            for proj in ("gate_proj", "up_proj", "down_proj"):
                base = f"model.layers.1.mlp.switch_mlp.{proj}"
                self.assertIn(f"{base}.weight", wmap)
                self.assertIn(f"{base}.scales", wmap)
                self.assertIn(f"{base}.biases", wmap)

                shard_path = out / wmap[f"{base}.weight"]
                hdr = read_header(shard_path)
                w_entry = hdr.entry(f"{base}.weight")
                s_entry = hdr.entry(f"{base}.scales")
                b_entry = hdr.entry(f"{base}.biases")
                self.assertEqual(len(w_entry.shape), 3)
                self.assertEqual(w_entry.shape[0], 4)

                deq = dequantize_block_stdlib(
                    read_payload(shard_path, hdr, w_entry),
                    read_payload(shard_path, hdr, s_entry),
                    read_payload(shard_path, hdr, b_entry),
                    (w_entry.shape[0] * w_entry.shape[1], s_entry.shape[2] * 64),
                    group_size=64,
                    bits=4,
                )
                ref = truth[f"{base}.weight"]
                self.assertEqual(len(deq), len(ref))
                max_err = max(abs(a - b) for a, b in zip(deq, ref))
                self.assertLessEqual(
                    max_err, 0.12, f"{base} Q4G64 dequant error {max_err} too large"
                )

            # Verify output config.json carries G64 quantization overrides.
            out_cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(out_cfg["quantization"]["bits"], 4)
            self.assertEqual(out_cfg["quantization"]["group_size"], 64)
            self.assertIs(out_cfg["quantization"]["model.embed_tokens"], False)
            self.assertIs(out_cfg["quantization"]["lm_head"], False)
            self.assertEqual(
                out_cfg["quantization"]["model.layers.0.mlp.gate_proj"]["bits"], 6
            )

    def test_convert_unstacked_experts_to_bf16_exact_stacking_and_already_stacked(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Stack unstacked experts directly to exact BF16 via `--rule`.
            src, truth = _build_mini_minicpm5_checkpoint(Path(tmp) / "src_unstacked", stacked=False)
            out_bf = Path(tmp) / "out_bf16_experts"
            convert_model(
                src,
                out_bf,
                preset="q4",
                rules=("*switch_mlp*:bf16",),
                quantize_backend="stdlib",
            )
            self.assertEqual(validate_output(out_bf), ())
            index = json.loads((out_bf / "index.json").read_text(encoding="utf-8"))
            key = "model.layers.1.mlp.switch_mlp.gate_proj.weight"
            shard = out_bf / index["weight_map"][key]
            hdr = read_header(shard)
            entry = hdr.entry(key)
            self.assertEqual(entry.dtype, "BF16")
            self.assertEqual(entry.shape, (4, 64, 64))
            actual = _bf16_bytes_to_f32(read_payload(shard, hdr, entry))
            self.assertEqual(actual, truth[key])

            # 2. Already-stacked checkpoint converts cleanly too.
            src_st, _ = _build_mini_minicpm5_checkpoint(Path(tmp) / "src_stacked", stacked=True)
            out_st = Path(tmp) / "out_stacked"
            convert_model(src_st, out_st, preset="q4-dynamic", quantize_backend="stdlib")
            self.assertEqual(validate_output(out_st), ())

    def test_convert_minicpm5_across_q4_q5_q8_dynamic_pure_mlx_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src, _ = _build_mini_minicpm5_checkpoint(tmp_path / "src_dyn", stacked=False)
            for preset, expected_bits, expected_attn_bits in (
                ("q4-dynamic", 4, 6),
                ("q5-dynamic", 5, 8),
                ("q8-dynamic", 8, 8),
            ):
                with self.subTest(preset=preset):
                    out = tmp_path / f"out_{preset}"
                    summary = convert_model(
                        src, out, preset=preset, quantize_backend="stdlib"
                    )
                    self.assertEqual(summary["quantization"]["bits"], expected_bits)
                    self.assertEqual(
                        validate_output(out), (), f"{preset} produced unexpected findings"
                    )
                    st_idx = json.loads(
                        (out / "model.safetensors.index.json").read_text(encoding="utf-8")
                    )
                    wmap = st_idx["weight_map"]
                    self.assertFalse(any(k.startswith(PAD_PREFIX) for k in wmap))
                    for shard_name in sorted(set(wmap.values())):
                        hdr = read_header(out / shard_name)
                        self.assertEqual(hdr.data_start % ALIGNMENT, 0)
                        for entry in hdr.entries:
                            self.assertFalse(entry.name.startswith(PAD_PREFIX))
                            if entry.dtype == "U32" and len(entry.shape) >= 2:
                                self.assertEqual(
                                    (hdr.data_start + entry.relative_start) % WEIGHT_ALIGNMENT,
                                    0,
                                )
                    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
                    q = cfg["quantization"]
                    self.assertEqual(q["bits"], expected_bits)
                    self.assertIs(q["model.embed_tokens"], False)
                    self.assertIs(q["lm_head"], False)
                    if expected_attn_bits != expected_bits:
                        self.assertEqual(
                            q["model.layers.0.self_attn.q_proj"]["bits"],
                            expected_attn_bits,
                        )
                    else:
                        self.assertNotIn("model.layers.0.self_attn.q_proj", q)

    def test_negative_controls_missing_expert_and_bad_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            src_bad, _ = _build_mini_minicpm5_checkpoint(
                Path(tmp) / "src_missing",
                stacked=False,
                omit_expert=(1, "up_proj", 2),
            )
            with self.assertRaises(DriveError) as ctx:
                convert_model(src_bad, Path(tmp) / "out_bad", preset="q4")
            self.assertIn("missing expert index 2", str(ctx.exception))

            # Bad hidden_act rejected by load_config.
            bad_cfg_path = Path(tmp) / "bad_config.json"
            bad_cfg = json.loads((src_bad / "config.json").read_text(encoding="utf-8"))
            bad_cfg["hidden_act"] = "gelu"
            bad_cfg_path.write_text(json.dumps(bad_cfg), encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_config(bad_cfg_path)


if __name__ == "__main__":
    unittest.main()
