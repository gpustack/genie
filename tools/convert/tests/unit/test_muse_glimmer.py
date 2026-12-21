"""Unit and negative-control tests for the Muse Glimmer 1.5 converter adapter."""

from __future__ import annotations

import json
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from convert.convert.awq import (
    AwqPlan,
    _layer_projection_groups,
    apply_awq_scale_to_bf16_payload,
)
from convert.convert.classify import classify_keys
from convert.convert.drive import DriveError, convert_model
from convert.convert.layout import ALIGNMENT
from convert.convert.manifest import (
    ManifestError,
    load as load_manifest,
    resolve_precision_plan,
    validate_against_keys,
)
from convert.convert.models.muse_glimmer import (
    MUSE_GLIMMER_EOM_TOKEN_ID,
    MUSE_GLIMMER_MANIFEST_PATH,
    MUSE_GLIMMER_REQUIRED_RUNTIME_FILES,
    is_muse_glimmer_zero_centered_norm,
    source_uses_zero_centered_norms,
    validate_muse_glimmer_config,
)
from convert.convert.profile import ConfigError
from convert.convert.quantize import bf16_u16_to_f32, f32_to_bf16_u16
from convert.convert.reader import read_header, read_payload
from convert.convert.validate import SAFETENSORS_INDEX_NAME, validate_output


def _bf16_const(count: int, value: float) -> bytes:
    u16 = f32_to_bf16_u16(value)
    return struct.pack(f"<{count}H", *([u16] * count))


def _bf16_pattern(count: int, salt: int = 1) -> bytes:
    vals = [(((i * 29 + salt * 7) % 113) - 56) / 32.0 for i in range(count)]
    return struct.pack(f"<{count}H", *(f32_to_bf16_u16(v) for v in vals))


def _write_safetensors(
    path: Path,
    tensors: list[tuple[str, str, tuple[int, ...], bytes]],
    *,
    force_mod16_8: bool = False,
    pad_to_64: bool = False,
) -> int:
    header: dict[str, dict] = {}
    body = bytearray()
    offset = 0
    for name, dtype, shape, payload in sorted(tensors, key=lambda x: x[0]):
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(payload)],
        }
        offset += len(payload)
        body.extend(payload)
    blob = json.dumps(header, separators=(",", ":")).encode("utf-8")
    if pad_to_64:
        blob += b" " * ((-(8 + len(blob))) % ALIGNMENT)
    elif force_mod16_8:
        rem = (8 + len(blob)) % 16
        blob += b" " * ((8 - rem) % 16)
    data_start = 8 + len(blob)
    if force_mod16_8:
        assert data_start % 16 == 8
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + bytes(body))
    return data_start


def _muse_glimmer_config(
    *,
    num_layers: int = 4,
    hidden_size: int = 64,
    intermediate_size: int = 128,
    vision_layers: int = 2,
) -> dict:
    layer_types = [
        "full_attention" if (i + 1) % 4 == 0 else "sliding_attention"
        for i in range(num_layers)
    ]
    layer_rope_theta = [
        0 if kind == "full_attention" else 500000.0 for kind in layer_types
    ]
    v_types = [
        "full_attention" if (i + 1) % 4 == 0 or i == vision_layers - 1 else "window_attention"
        for i in range(vision_layers)
    ]
    return {
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "dtype": "bfloat16",
        "image_token_id": 200092,
        "video_token_id": 200091,
        "model_type": "muse_glimmer",
        "out_hidden_size": hidden_size,
        "projector_hidden_act": "gelu",
        "projector_hidden_size": 64,
        "text_config": {
            "model_type": "muse_glimmer_text",
            "attention_bias": False,
            "bos_token_id": 200000,
            "eos_token_id": 200001,
            "pad_token_id": 200018,
            "final_logit_softcapping": 20.0,
            "output_multiplier": 0.19611613513818404,
            "qk_scale_factor": 3.87,
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "hidden_activation": "silu",
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "num_hidden_layers": num_layers,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "sliding_window": 2048,
            "max_position_embeddings": 1048576,
            "vocab_size": 16,
            "tie_word_embeddings": False,
            "layer_types": layer_types,
            "layer_rope_theta": layer_rope_theta,
        },
        "vision_config": {
            "model_type": "muse_glimmer_vision",
            "hidden_act": "gelu",
            "hidden_size": 64,
            "intermediate_size": 64,
            "layer_norm_eps": 1e-5,
            "layer_types": v_types,
            "max_position_embeddings": 1024,
            "merge_size": 2,
            "num_attention_heads": 4,
            "num_hidden_layers": vision_layers,
            "patch_size": 14,
            "patch_temporal": 2,
            "pos_emb_height": 32,
            "pos_emb_width": 32,
            "use_ij_pos_encoding": True,
            "video_compression_ratio": 4,
        },
    }


def _full_1436_key_inventory() -> list[str]:
    keys = [
        "lm_head.weight",
        "model.language_model.embed_tokens.weight",
        "model.language_model.norm.weight",
        "model.vision_adapter.fc1.weight",
        "model.vision_adapter.fc2.weight",
        "model.vision_projection.weight",
        "model.vision_tower.ln_post.bias",
        "model.vision_tower.ln_post.weight",
        "model.vision_tower.ln_pre.bias",
        "model.vision_tower.ln_pre.weight",
        "model.vision_tower.patch_embedder.patch_embedding.weight",
        "model.vision_tower.patch_embedder.position_embedding_table.weight",
    ]
    for i in range(52):
        p = f"model.language_model.layers.{i}."
        keys.extend(
            [
                f"{p}input_layernorm.weight",
                f"{p}post_attention_layernorm.weight",
                f"{p}pre_feedforward_layernorm.weight",
                f"{p}post_feedforward_layernorm.weight",
                f"{p}self_attn.q_proj.weight",
                f"{p}self_attn.k_proj.weight",
                f"{p}self_attn.v_proj.weight",
                f"{p}self_attn.o_proj.weight",
                f"{p}self_attn.gate_proj.weight",
                f"{p}mlp.gate_proj.weight",
                f"{p}mlp.up_proj.weight",
                f"{p}mlp.down_proj.weight",
            ]
        )
    for i in range(50):
        p = f"model.vision_tower.layers.{i}."
        keys.extend(
            [
                f"{p}attn.q_proj.bias",
                f"{p}attn.q_proj.weight",
                f"{p}attn.k_proj.bias",
                f"{p}attn.k_proj.weight",
                f"{p}attn.v_proj.bias",
                f"{p}attn.v_proj.weight",
                f"{p}attn.proj.bias",
                f"{p}attn.proj.weight",
                f"{p}mlp.fc1.bias",
                f"{p}mlp.fc1.weight",
                f"{p}mlp.fc2.bias",
                f"{p}mlp.fc2.weight",
                f"{p}norm1.bias",
                f"{p}norm1.weight",
                f"{p}norm2.bias",
                f"{p}norm2.weight",
            ]
        )
    return sorted(keys)


def _build_mini_muse_glimmer_checkpoint(
    root: Path,
    *,
    num_layers: int = 4,
    vision_layers: int = 2,
    unaligned_source_shard: bool = True,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    h = 64
    inter = 128
    vocab = 16
    cfg = _muse_glimmer_config(
        num_layers=num_layers,
        hidden_size=h,
        intermediate_size=inter,
        vision_layers=vision_layers,
    )
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (root / "generation_config.json").write_text(
        json.dumps(
            {
                "bos_token_id": 200000,
                "eos_token_id": [200001, 200008],
                "pad_token_id": 200018,
                "do_sample": True,
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 64,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (root / "tokenizer.json").write_text("{}", encoding="utf-8")
    (root / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (root / "processor_config.json").write_text(
        json.dumps(
            {
                "processor_class": "MuseGlimmerProcessor",
                "image_processor": {"patch_size": 14, "merge_size": 2, "max_image_tokens": 4096},
                "video_processor": {"fps": 2.0, "num_frames": 600, "video_compression_ratio": 4},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (root / "chat_template.jinja").write_text(
        "{%- generation %}{{ message.content }}{%- endgeneration %}\n",
        encoding="utf-8",
    )

    tensors: list[tuple[str, str, tuple[int, ...], bytes]] = [
        ("lm_head.weight", "BF16", (vocab, h), _bf16_pattern(vocab * h, 1)),
        ("model.language_model.embed_tokens.weight", "BF16", (vocab, h), _bf16_pattern(vocab * h, 2)),
        # Zero-centered final norm (~ -0.02 upstream).
        ("model.language_model.norm.weight", "BF16", (h,), _bf16_const(h, -0.02)),
        # Vision adapter & projection (2D shapes divisible by 64 to prove rule-based preservation).
        ("model.vision_adapter.fc1.weight", "BF16", (64, 64), _bf16_pattern(64 * 64, 3)),
        ("model.vision_adapter.fc2.weight", "BF16", (64, 64), _bf16_pattern(64 * 64, 4)),
        ("model.vision_projection.weight", "BF16", (h, 64), _bf16_pattern(h * 64, 5)),
        ("model.vision_tower.ln_pre.weight", "BF16", (64,), _bf16_const(64, 1.0)),
        ("model.vision_tower.ln_pre.bias", "BF16", (64,), _bf16_const(64, 0.0)),
        ("model.vision_tower.ln_post.weight", "BF16", (64,), _bf16_const(64, 1.0)),
        ("model.vision_tower.ln_post.bias", "BF16", (64,), _bf16_const(64, 0.0)),
        (
            "model.vision_tower.patch_embedder.patch_embedding.weight",
            "BF16",
            (64, 64),
            _bf16_pattern(64 * 64, 6),
        ),
        (
            "model.vision_tower.patch_embedder.position_embedding_table.weight",
            "BF16",
            (64, 64),
            _bf16_pattern(64 * 64, 7),
        ),
    ]
    for i in range(num_layers):
        p = f"model.language_model.layers.{i}."
        salt = 10 + i * 20
        # Raw upstream zero-centered norm distribution (post_attention ~ -0.48!).
        tensors.extend(
            [
                (f"{p}input_layernorm.weight", "BF16", (h,), _bf16_const(h, -0.05)),
                (f"{p}post_attention_layernorm.weight", "BF16", (h,), _bf16_const(h, -0.48)),
                (f"{p}pre_feedforward_layernorm.weight", "BF16", (h,), _bf16_const(h, 0.20)),
                (f"{p}post_feedforward_layernorm.weight", "BF16", (h,), _bf16_const(h, -0.31)),
                (f"{p}self_attn.q_proj.weight", "BF16", (h, h), _bf16_pattern(h * h, salt + 1)),
                (f"{p}self_attn.k_proj.weight", "BF16", (32, h), _bf16_pattern(32 * h, salt + 2)),
                (f"{p}self_attn.v_proj.weight", "BF16", (32, h), _bf16_pattern(32 * h, salt + 3)),
                (f"{p}self_attn.o_proj.weight", "BF16", (h, h), _bf16_pattern(h * h, salt + 4)),
                (f"{p}self_attn.gate_proj.weight", "BF16", (h, h), _bf16_pattern(h * h, salt + 5)),
                (f"{p}mlp.gate_proj.weight", "BF16", (inter, h), _bf16_pattern(inter * h, salt + 6)),
                (f"{p}mlp.up_proj.weight", "BF16", (inter, h), _bf16_pattern(inter * h, salt + 7)),
                (f"{p}mlp.down_proj.weight", "BF16", (h, inter), _bf16_pattern(h * inter, salt + 8)),
            ]
        )
    for i in range(vision_layers):
        p = f"model.vision_tower.layers.{i}."
        salt = 200 + i * 10
        tensors.extend(
            [
                (f"{p}attn.q_proj.weight", "BF16", (64, 64), _bf16_pattern(64 * 64, salt + 1)),
                (f"{p}attn.q_proj.bias", "BF16", (64,), _bf16_const(64, 0.0)),
                (f"{p}attn.k_proj.weight", "BF16", (64, 64), _bf16_pattern(64 * 64, salt + 2)),
                (f"{p}attn.k_proj.bias", "BF16", (64,), _bf16_const(64, 0.0)),
                (f"{p}attn.v_proj.weight", "BF16", (64, 64), _bf16_pattern(64 * 64, salt + 3)),
                (f"{p}attn.v_proj.bias", "BF16", (64,), _bf16_const(64, 0.0)),
                (f"{p}attn.proj.weight", "BF16", (64, 64), _bf16_pattern(64 * 64, salt + 4)),
                (f"{p}attn.proj.bias", "BF16", (64,), _bf16_const(64, 0.0)),
                (f"{p}mlp.fc1.weight", "BF16", (64, 64), _bf16_pattern(64 * 64, salt + 5)),
                (f"{p}mlp.fc1.bias", "BF16", (64,), _bf16_const(64, 0.0)),
                (f"{p}mlp.fc2.weight", "BF16", (64, 64), _bf16_pattern(64 * 64, salt + 6)),
                (f"{p}mlp.fc2.bias", "BF16", (64,), _bf16_const(64, 0.0)),
                # Vision LayerNorms are one-centered and must NEVER be shifted by +1.0.
                (f"{p}norm1.weight", "BF16", (64,), _bf16_const(64, 1.0)),
                (f"{p}norm1.bias", "BF16", (64,), _bf16_const(64, 0.0)),
                (f"{p}norm2.weight", "BF16", (64,), _bf16_const(64, 1.0)),
                (f"{p}norm2.bias", "BF16", (64,), _bf16_const(64, 0.0)),
            ]
        )

    shard_name = "model-00001-of-00001.safetensors"
    _write_safetensors(root / shard_name, tensors, force_mod16_8=unaligned_source_shard)
    weight_map = {name: shard_name for name, _, _, _ in tensors}
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )
    return root


def _build_mini_dflash2_speculator(root: Path, *, force_mod16_8: bool = True) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "sliding_window": 2048,
        "num_target_layers": 52,
        "vocab_size": 16,
        "dtype": "bfloat16",
        "dflash_config": {
            "block_size": 16,
            "mask_token_id": 201818,
            "target_layer_ids": [1, 13, 25, 37, 49],
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 256,
            "selector_top_k": 16,
        },
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    _write_safetensors(
        root / "model.safetensors",
        [
            ("fc.weight", "BF16", (64, 64), _bf16_pattern(64 * 64, 99)),
            ("hidden_norm.weight", "BF16", (64,), _bf16_const(64, 0.34)),
            ("norm.weight", "BF16", (64,), _bf16_const(64, 0.50)),
        ],
        force_mod16_8=force_mod16_8,
    )
    return root


def _run_cli_validate(out_dir: Path) -> subprocess.CompletedProcess[str]:
    tools_dir = Path(__file__).resolve().parents[3]
    return subprocess.run(
        [sys.executable, "-m", "convert", "validate", "--out", str(out_dir)],
        cwd=str(tools_dir),
        capture_output=True,
        text=True,
        check=False,
    )


def _read_tensor_f32(shard_path: Path, key: str) -> list[float]:
    hdr = read_header(shard_path)
    raw = read_payload(shard_path, hdr, hdr.entry(key))
    u16s = struct.unpack(f"<{len(raw) // 2}H", raw)
    return [bf16_u16_to_f32(u) for u in u16s]


class MuseGlimmerManifestAndConfigTest(unittest.TestCase):
    def test_manifest_classifies_all_1436_upstream_keys_disjointly(self):
        manifest = load_manifest(MUSE_GLIMMER_MANIFEST_PATH)
        keys = _full_1436_key_inventory()
        self.assertEqual(len(keys), 1436)

        validate_against_keys(manifest, keys)
        cls = classify_keys(keys, manifest)
        self.assertEqual(cls.excluded, ())
        # Quantized: 52*(5 attn + 3 mlp) + embed + lm_head = 418.
        self.assertEqual(len(cls.quantized), 418)
        # Preserved: 809 vision + 1 final norm + 52*4 layer norms = 1018.
        self.assertEqual(len(cls.preserved), 1018)
        self.assertEqual(cls.total, 1436)

    def test_vision_prefixes_are_refused_by_validate_and_rules(self):
        manifest = load_manifest(MUSE_GLIMMER_MANIFEST_PATH)
        cls = classify_keys(_full_1436_key_inventory(), manifest)
        for bad_rule in (
            "model.vision_tower.layers.0.mlp.fc1.weight:4",
            "model.vision_adapter.fc1.weight:4",
            "model.vision_projection.weight:4",
        ):
            with self.subTest(rule=bad_rule):
                with self.assertRaises(ManifestError):
                    resolve_precision_plan(cls, manifest, preset="q4-dynamic", rules=(bad_rule,))

    def test_config_validation_accepts_valid_and_rejects_mutations(self):
        base = _muse_glimmer_config(num_layers=52, vision_layers=50)
        validate_muse_glimmer_config(base)

        mutations = [
            ("wrong model_type", lambda c: c.__setitem__("model_type", "qwen3_5")),
            (
                "wrong text model_type",
                lambda c: c["text_config"].__setitem__("model_type", "qwen3_5_text"),
            ),
            ("tied embeddings", lambda c: c["text_config"].__setitem__("tie_word_embeddings", True)),
            (
                "nonzero rope on full_attention",
                lambda c: c["text_config"]["layer_rope_theta"].__setitem__(3, 500000.0),
            ),
            (
                "zero rope on sliding_attention",
                lambda c: c["text_config"]["layer_rope_theta"].__setitem__(0, 0),
            ),
            (
                "zero softcap",
                lambda c: c["text_config"].__setitem__("final_logit_softcapping", 0.0),
            ),
            (
                "negative qk_scale_factor",
                lambda c: c["text_config"].__setitem__("qk_scale_factor", -1.0),
            ),
            (
                "zero post_norm_eps",
                lambda c: c["text_config"].__setitem__("post_norm_eps", 0.0),
            ),
            (
                "bad vision layer_types",
                lambda c: c["vision_config"]["layer_types"].__setitem__(0, "causal"),
            ),
            (
                "non-divisible heads",
                lambda c: c["text_config"].__setitem__("num_key_value_heads", 3),
            ),
        ]
        for label, mutate in mutations:
            with self.subTest(case=label):
                cfg = json.loads(json.dumps(base))
                mutate(cfg)
                with self.assertRaises(ConfigError):
                    validate_muse_glimmer_config(cfg)

    def test_zero_centered_norm_helper_excludes_final_norm_vision_and_pre_sanitized(self):
        self.assertFalse(is_muse_glimmer_zero_centered_norm("model.language_model.norm.weight"))
        self.assertTrue(
            is_muse_glimmer_zero_centered_norm(
                "model.language_model.layers.0.post_attention_layernorm.weight"
            )
        )
        self.assertTrue(
            is_muse_glimmer_zero_centered_norm(
                "model.language_model.layers.0.pre_feedforward_layernorm.weight"
            )
        )
        self.assertFalse(
            is_muse_glimmer_zero_centered_norm("model.vision_tower.layers.0.norm1.weight")
        )
        self.assertFalse(
            is_muse_glimmer_zero_centered_norm("model.vision_tower.ln_post.weight")
        )
        self.assertTrue(source_uses_zero_centered_norms({}, {}, _muse_glimmer_config()))
        sanitized = _muse_glimmer_config()
        sanitized["quantization"] = {"mode": "affine", "bits": 4, "group_size": 64}
        self.assertFalse(source_uses_zero_centered_norms({}, {}, sanitized))


class MuseGlimmerConversionAndValidationTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.source = _build_mini_muse_glimmer_checkpoint(
            self.tmp / "alice_10.20.30.40" / "Muse-Glimmer-1.5-30B",
            num_layers=4,
            vision_layers=2,
            unaligned_source_shard=True,
        )

    def test_q4_dynamic_preserves_vision_norms_and_keeps_ffn_at_q4g64(self):
        spec_dir = _build_mini_dflash2_speculator(
            self.tmp / "alice_10.20.30.40" / "Muse-Glimmer-1.5-30B-assistant",
            force_mod16_8=True,
        )
        out = self.tmp / "out_q4_dynamic"
        convert_model(
            self.source,
            out,
            preset="q4-dynamic",
            speculator=spec_dir,
            quantize_backend="stdlib",
        )

        # CLI validate exits 0 with zero findings (including data_base%16==8 speculator).
        proc = _run_cli_validate(out)
        self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr} stdout={proc.stdout}")

        out_cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
        q = out_cfg["quantization"]
        self.assertEqual((q["mode"], q["bits"], q["group_size"]), ("affine", 4, 64))

        # Every FFN projection across all 4 layers stays at base Q4G64 (no override) for ANE.
        for i in range(4):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                mod = f"model.language_model.layers.{i}.mlp.{proj}"
                self.assertNotIn(mod, q, f"{mod} must stay Q4G64 for ANE co-prefill")
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj"):
                mod = f"model.language_model.layers.{i}.self_attn.{proj}"
                self.assertEqual(q[mod], {"bits": 6, "group_size": 64})
        self.assertEqual(q["model.language_model.embed_tokens"], {"bits": 8, "group_size": 64})
        self.assertEqual(q["lm_head"], {"bits": 8, "group_size": 64})

        # Verify vision tensors & text RMSNorms are BF16: 4 layer sandwich norms
        # were folded +1.0 while final `model.language_model.norm.weight` and ViT
        # norms stayed untouched.
        out_shard = out / "model-00001-of-00001-mixed-g64.safetensors"
        hdr = read_header(out_shard)
        self.assertEqual(hdr.entry("model.vision_projection.weight").dtype, "BF16")
        self.assertEqual(hdr.entry("model.vision_adapter.fc1.weight").dtype, "BF16")
        self.assertEqual(hdr.entry("model.vision_tower.layers.0.mlp.fc1.weight").dtype, "BF16")
        self.assertAlmostEqual(
            _read_tensor_f32(out_shard, "model.language_model.layers.0.post_attention_layernorm.weight")[0],
            0.52,
            delta=0.02,
        )
        self.assertAlmostEqual(
            _read_tensor_f32(out_shard, "model.language_model.layers.0.pre_feedforward_layernorm.weight")[0],
            1.20,
            delta=0.02,
        )
        self.assertAlmostEqual(
            _read_tensor_f32(out_shard, "model.language_model.norm.weight")[0],
            -0.02,
            delta=0.02,
        )
        self.assertAlmostEqual(
            _read_tensor_f32(out_shard, "model.vision_tower.layers.0.norm1.weight")[0],
            1.0,
            delta=0.01,
        )

        # chat_template.jinja has HF-only {% generation %} tags stripped.
        jinja = (out / "chat_template.jinja").read_text(encoding="utf-8")
        self.assertNotIn("generation", jinja)

        # Profile records one_centered centering and portable speculator metadata.
        profile = json.loads((out / "profile.json").read_text(encoding="utf-8"))
        self.assertEqual(profile["norm_weight_centering"], "one_centered")
        self.assertEqual(profile["speculator"]["path"], "speculator")
        self.assertEqual(profile["speculator"]["architectures"], ["DFlash2DraftModel"])
        self.assertNotIn(str(self.tmp), json.dumps(profile["speculator"]))

        # README.md contains zero local host paths, usernames, IPs, or secrets.
        readme = (out / "README.md").read_text(encoding="utf-8")
        self.assertIn("meta-models/Muse-Glimmer-1.5-30B", readme)
        self.assertIn("license: apache-2.0", readme)
        self.assertNotIn(str(self.tmp), readme)
        self.assertNotIn("alice", readme)
        self.assertIsNone(re.search(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", readme))
        self.assertNotIn("/Users/", readme)

    def test_q5_q6_and_q8_dynamic_presets_validate_cleanly(self):
        expected = (
            ("q5-dynamic", 5, {"bits": 8, "group_size": 64}, {"bits": 8, "group_size": 64}),
            ("q6-dynamic", 6, {"bits": 8, "group_size": 64}, {"bits": 8, "group_size": 64}),
            ("q8-dynamic", 8, None, False),
        )
        for preset, base_bits, attn_override, boundary_override in expected:
            with self.subTest(preset=preset):
                out = self.tmp / f"out_{preset}"
                convert_model(self.source, out, preset=preset, quantize_backend="stdlib")
                self.assertEqual(validate_output(out), ())
                q = json.loads((out / "config.json").read_text(encoding="utf-8"))["quantization"]
                self.assertEqual((q["bits"], q["group_size"]), (base_bits, 64))
                self.assertNotIn("model.language_model.layers.0.mlp.gate_proj", q)
                if attn_override is None:
                    self.assertNotIn("model.language_model.layers.0.self_attn.q_proj", q)
                else:
                    self.assertEqual(q["model.language_model.layers.0.self_attn.q_proj"], attn_override)
                self.assertEqual(q["lm_head"], boundary_override)
                self.assertEqual(q["model.language_model.embed_tokens"], boundary_override)

    def test_preserve_sensitive_tiers_and_non_expert_refusal(self):
        for tier, expected_false, expected_quantized in (
            (
                "gates",
                (
                    "model.language_model.embed_tokens",
                    "model.language_model.layers.0.self_attn.gate_proj",
                ),
                ("lm_head", "model.language_model.layers.0.self_attn.q_proj"),
            ),
            (
                "sensitive",
                (
                    "model.language_model.embed_tokens",
                    "lm_head",
                    "model.language_model.layers.0.self_attn.gate_proj",
                ),
                ("model.language_model.layers.0.self_attn.q_proj",),
            ),
            (
                "trunk",
                (
                    "model.language_model.embed_tokens",
                    "lm_head",
                    "model.language_model.layers.0.self_attn.q_proj",
                    "model.language_model.layers.0.self_attn.gate_proj",
                ),
                ("model.language_model.layers.0.mlp.gate_proj",),
            ),
        ):
            with self.subTest(tier=tier):
                out = self.tmp / f"out_ps_{tier}"
                convert_model(
                    self.source,
                    out,
                    preset="q4-dynamic",
                    preserve_sensitive=tier,
                    quantize_backend="stdlib",
                )
                self.assertEqual(validate_output(out), ())
                q = json.loads((out / "config.json").read_text(encoding="utf-8"))["quantization"]
                for mod in expected_false:
                    self.assertIs(q.get(mod), False, f"{tier}: expected {mod} False")
                for mod in expected_quantized:
                    self.assertIsNot(q.get(mod), False, f"{tier}: expected {mod} quantized")

        with self.assertRaises(DriveError) as caught:
            convert_model(
                self.source,
                self.tmp / "out_ps_non_expert",
                preset="q4-dynamic",
                preserve_sensitive="non-expert",
                quantize_backend="stdlib",
            )
        self.assertIn("muse_glimmer", str(caught.exception))
        self.assertIn("non-expert", str(caught.exception))

    def test_awq_groups_and_virtual_norm_and_weight_folding(self):
        # Verify `_layer_projection_groups` targets `pre_feedforward_layernorm` (not `post_attention_layernorm`).
        keys = (
            "model.language_model.layers.0.input_layernorm.weight",
            "model.language_model.layers.0.post_attention_layernorm.weight",
            "model.language_model.layers.0.pre_feedforward_layernorm.weight",
            "model.language_model.layers.0.self_attn.q_proj.weight",
            "model.language_model.layers.0.self_attn.gate_proj.weight",
            "model.language_model.layers.0.mlp.gate_proj.weight",
            "model.language_model.layers.0.mlp.up_proj.weight",
        )
        groups = dict(_layer_projection_groups(keys, num_layers=1))
        self.assertIn(
            "model.language_model.layers.0.self_attn.gate_proj.weight",
            groups["model.language_model.layers.0.input_layernorm.weight"],
        )
        self.assertIn(
            "model.language_model.layers.0.pre_feedforward_layernorm.weight",
            groups,
        )
        self.assertNotIn(
            "model.language_model.layers.0.post_attention_layernorm.weight",
            groups,
        )

        # End-to-end AWQ plan applies both +1.0 sanitization and 1/s scaling cleanly.
        norm_key = "model.language_model.layers.0.pre_feedforward_layernorm.weight"
        proj_key = "model.language_model.layers.0.mlp.gate_proj.weight"
        scales = tuple(2.0 if i < 8 else 0.8 for i in range(64))
        plan = AwqPlan(
            norm_scales={norm_key: scales},
            weight_scales={proj_key: scales},
            norm_offset=1.0,
            summary={"groups_calibrated": 1, "mean_alpha": 0.5},
        )
        out_awq = self.tmp / "out_awq"
        out_rtn = self.tmp / "out_rtn"
        convert_model(self.source, out_rtn, preset="q4-dynamic", quantize_backend="stdlib")
        summary = convert_model(
            self.source,
            out_awq,
            preset="q4-dynamic",
            method="awq",
            awq_plan=plan,
            quantize_backend="stdlib",
        )
        self.assertEqual(summary["method"], "awq")
        self.assertEqual(validate_output(out_awq), ())

        src_shard = self.source / "model-00001-of-00001.safetensors"
        awq_shard = out_awq / "model-00001-of-00001-mixed-g64.safetensors"
        rtn_shard = out_rtn / "model-00001-of-00001-mixed-g64.safetensors"
        src_h = read_header(src_shard)
        awq_h = read_header(awq_shard)
        rtn_h = read_header(rtn_shard)
        src_norm = bytes(read_payload(src_shard, src_h, src_h.entry(norm_key)))
        awq_norm = bytes(read_payload(awq_shard, awq_h, awq_h.entry(norm_key)))
        # (w_raw + 1.0) / s (one-centered) must match fold(+1.0) followed by /s.
        expected_norm = apply_awq_scale_to_bf16_payload(
            src_norm, scales, inverse=True, norm_offset=1.0
        )
        # Convert `((w + 1) / s - 1)` expectation to one-centered `(w + 1) / s`.
        exp_u16 = struct.unpack("<64H", expected_norm)
        expected_one = struct.pack(
            "<64H", *(f32_to_bf16_u16(bf16_u16_to_f32(u) + 1.0) for u in exp_u16)
        )
        self.assertEqual(awq_norm, expected_one)
        # Downstream projection scales differ from RTN because pre_scales were applied.
        self.assertNotEqual(
            bytes(read_payload(awq_shard, awq_h, awq_h.entry(proj_key))),
            bytes(read_payload(rtn_shard, rtn_h, rtn_h.entry(proj_key))),
        )

    def test_validate_negative_controls_return_nonzero(self):
        spec_dir = _build_mini_dflash2_speculator(self.tmp / "spec_ok", force_mod16_8=True)
        base_out = self.tmp / "base_valid"
        convert_model(
            self.source,
            base_out,
            preset="q4-dynamic",
            speculator=spec_dir,
            quantize_backend="stdlib",
        )
        self.assertEqual(_run_cli_validate(base_out).returncode, 0)

        # 1. Wrong group_size in index.json.
        bad_gs = self.tmp / "neg_group_size"
        shutil.copytree(base_out, bad_gs)
        idx = json.loads((bad_gs / "index.json").read_text(encoding="utf-8"))
        idx["metadata"]["quantization"]["group_size"] = 128
        (bad_gs / "index.json").write_text(json.dumps(idx, indent=2), encoding="utf-8")
        res = _run_cli_validate(bad_gs)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("group_size", res.stderr)

        # 2. Quantized vision weight (replace BF16 vision_projection with U32).
        bad_vis = self.tmp / "neg_quant_vision"
        shutil.copytree(base_out, bad_vis)
        shard_path = bad_vis / "model-00001-of-00001-mixed-g64.safetensors"
        hdr = read_header(shard_path)
        entries = []
        for e in hdr.entries:
            payload = bytes(read_payload(shard_path, hdr, e))
            dtype = "U32" if e.name == "model.vision_projection.weight" else e.dtype
            shape = (64, 32) if e.name == "model.vision_projection.weight" else e.shape
            entries.append((e.name, dtype, shape, payload))
        _write_safetensors(shard_path, entries, pad_to_64=True)
        res = _run_cli_validate(bad_vis)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("vision", res.stderr.lower())

        # 3. Missing text RMSNorm tensor.
        bad_miss = self.tmp / "neg_missing_norm"
        shutil.copytree(base_out, bad_miss)
        m_shard = bad_miss / "model-00001-of-00001-mixed-g64.safetensors"
        m_hdr = read_header(m_shard)
        drop_key = "model.language_model.layers.0.pre_feedforward_layernorm.weight"
        kept = [
            (e.name, e.dtype, e.shape, bytes(read_payload(m_shard, m_hdr, e)))
            for e in m_hdr.entries
            if e.name != drop_key
        ]
        drop_nbytes = m_hdr.entry(drop_key).nbytes
        _write_safetensors(m_shard, kept, pad_to_64=True)
        for idx_name in ("index.json", SAFETENSORS_INDEX_NAME):
            doc = json.loads((bad_miss / idx_name).read_text(encoding="utf-8"))
            doc["weight_map"].pop(drop_key)
            doc["metadata"]["total_size"] -= drop_nbytes
            (bad_miss / idx_name).write_text(json.dumps(doc, indent=2), encoding="utf-8")
        res = _run_cli_validate(bad_miss)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn(drop_key, res.stderr)

        # 4. Unsanitized zero-centered text RMSNorm (mean < 0.25).
        bad_norm = self.tmp / "neg_zero_centered_norm"
        shutil.copytree(base_out, bad_norm)
        n_shard = bad_norm / "model-00001-of-00001-mixed-g64.safetensors"
        n_hdr = read_header(n_shard)
        norm_entries = []
        for e in n_hdr.entries:
            payload = bytes(read_payload(n_shard, n_hdr, e))
            if e.name.endswith("layernorm.weight"):
                payload = _bf16_const(len(payload) // 2, -0.1)
            norm_entries.append((e.name, e.dtype, e.shape, payload))
        _write_safetensors(n_shard, norm_entries, pad_to_64=True)
        res = _run_cli_validate(bad_norm)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("zero-centered", res.stderr)

        # 5. `<|eom|>` (200007) mistakenly listed in eos_token_id.
        bad_eos = self.tmp / "neg_eom_eos"
        shutil.copytree(base_out, bad_eos)
        gen = json.loads((bad_eos / "generation_config.json").read_text(encoding="utf-8"))
        gen["eos_token_id"] = [200001, MUSE_GLIMMER_EOM_TOKEN_ID]
        (bad_eos / "generation_config.json").write_text(json.dumps(gen), encoding="utf-8")
        res = _run_cli_validate(bad_eos)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn(str(MUSE_GLIMMER_EOM_TOKEN_ID), res.stderr)

        # 6. Truncated/corrupted speculator safetensors shard.
        bad_spec = self.tmp / "neg_corrupt_spec"
        shutil.copytree(base_out, bad_spec)
        spec_st = bad_spec / "speculator" / "model.safetensors"
        spec_st.write_bytes(spec_st.read_bytes()[:-16])
        res = _run_cli_validate(bad_spec)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("speculator", res.stderr.lower())

        # 7. Missing required runtime file (processor_config.json).
        bad_rt = self.tmp / "neg_missing_rt"
        shutil.copytree(base_out, bad_rt)
        self.assertIn("processor_config.json", MUSE_GLIMMER_REQUIRED_RUNTIME_FILES)
        (bad_rt / "processor_config.json").unlink()
        res = _run_cli_validate(bad_rt)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("processor_config.json", res.stderr)

        # 8. Missing `text_config.num_hidden_layers` produces a finding (no KeyError).
        bad_layers = self.tmp / "neg_missing_layers"
        shutil.copytree(base_out, bad_layers)
        cfg = json.loads((bad_layers / "config.json").read_text(encoding="utf-8"))
        del cfg["text_config"]["num_hidden_layers"]
        (bad_layers / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        res = _run_cli_validate(bad_layers)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("num_hidden_layers", res.stderr)

    def test_awq_norm_fold_rejects_unpromoted_f32_virtual_tensor(self) -> None:
        from convert.convert.drive import DriveError, _write_virtual_verbatim_module
        from convert.convert.models.qwen4 import RowSliceSegment, VirtualTensorSpec
        from convert.convert.reader import read_header

        shard = self.tmp / "f32_norm.safetensors"
        header_dict = {
            "model.language_model.layers.0.input_layernorm.weight": {
                "dtype": "F32",
                "shape": [4],
                "data_offsets": [0, 16],
            }
        }
        header_bytes = json.dumps(header_dict).encode("utf-8")
        payload = struct.pack("<4f", 1.0, 1.0, 1.0, 1.0)
        shard.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + payload)

        hdr = read_header(shard)
        entry = hdr.entry("model.language_model.layers.0.input_layernorm.weight")
        vspec = VirtualTensorSpec(
            name=entry.name,
            dtype="F32",
            shape=(4,),
            nbytes=16,
            host_shard=shard.name,
            segments=(
                RowSliceSegment(
                    shard_name=shard.name,
                    shard_path=shard,
                    header=hdr,
                    entry=entry,
                    byte_offset=0,
                    row_count=1,
                    row_bytes=16,
                ),
            ),
            fold_norm_plus_one=False,
        )
        out_path = self.tmp / "out.bin"
        with out_path.open("wb") as fh:
            with self.assertRaises(DriveError):
                _write_virtual_verbatim_module(
                    vspec,
                    fh,
                    offset=0,
                    expected_nbytes=16,
                    promote_bf16=False,
                    block_bytes=64,
                    copy_bytes=64,
                    awq_scales=[1.0, 1.0, 1.0, 1.0],
                )


if __name__ == "__main__":
    unittest.main()
