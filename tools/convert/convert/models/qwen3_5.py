"""Qwen3.5 / Qwen3.8 (`qwen3_5` / `qwen3_5_text`) model adapter."""

from __future__ import annotations

import fnmatch
from pathlib import Path
from typing import Any

from . import (
    CONVERT_ROOT,
    PRESERVE_SENSITIVE_TIERS,
    ConfigError,
    ModelAdapter,
    PrecisionRule,
    ProfileError,
    base_profile_doc,
    linear_and_full_layers,
    text_config_of,
)

ARCHITECTURE = "Qwen3_5ForConditionalGeneration"
TEXT_ONLY_ARCHITECTURE = "Qwen3_5ForCausalLM"
MODEL_TYPE = "qwen3_5"
TEXT_MODEL_TYPE = "qwen3_5_text"
VISION_MODEL_TYPES = ("qwen3_5_vision", "qwen3_5")
CRATE_PATH = "crates/models/qwen3_5"

MANIFEST_PATH = CONVERT_ROOT / "manifest.toml"
QUANTIZED_CLASSES = (
    "linear_attention_projection",
    "full_attention_projection",
    "common_projection",
    "embedding_and_head",
)

REQUIRED_TEXT_FIELDS = (
    "num_hidden_layers",
    "hidden_size",
    "intermediate_size",
    "vocab_size",
    "layer_types",
)

# The runtime files the engine needs beside VLM weights.
RUNTIME_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
)

# Core runtime files required for text-only Qwen3_5ForCausalLM checkpoints.
TEXT_ONLY_REQUIRED_RUNTIME_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
)
TEXT_ONLY_OPTIONAL_RUNTIME_FILES = (
    "chat_template.jinja",
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
)

JOINT_HEAD_CONFIG_NAME = "joint_head_config.json"
JOINT_HEAD_WEIGHTS_NAME = "joint_head.safetensors"
JOINT_SCHEMA_MODULE_NAME = "joint_schema_model.py"
PROCESSOR_CONFIG_NAME = "processor_config.json"
PREPROCESSOR_CONFIG_NAME = "preprocessor_config.json"
VIDEO_PREPROCESSOR_CONFIG_NAME = "video_preprocessor_config.json"
GENERATION_CONFIG_NAME = "generation_config.json"
CHAT_TEMPLATE_NAME = "chat_template.jinja"
QWEN3_5_EXTRA_OPTIONAL_RUNTIME_FILES = (
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
)

# CF-8. The declared one-time load transforms.
NORM_OFFSET_TARGETS = (
    "*.input_layernorm.weight",
    "*.post_attention_layernorm.weight",
    "*.self_attn.q_norm.weight",
    "*.self_attn.k_norm.weight",
    "model.language_model.norm.weight",
)
TEXT_ONLY_NORM_OFFSET_TARGETS = (
    "*.input_layernorm.weight",
    "*.post_attention_layernorm.weight",
    "*.self_attn.q_norm.weight",
    "*.self_attn.k_norm.weight",
    "model.norm.weight",
)
CONV_TRANSPOSE_TARGETS = ("model.language_model.layers.*.linear_attn.conv1d.weight",)
TEXT_ONLY_CONV_TRANSPOSE_TARGETS = ("model.layers.*.linear_attn.conv1d.weight",)
MTP_EXTRA_NORM_OFFSET_TARGETS = (
    "mtp.pre_fc_norm_embedding.weight",
    "mtp.pre_fc_norm_hidden.weight",
    "mtp.norm.weight",
)


def is_qwen3_5_config(config: dict) -> bool:
    """Return True when `config` describes a `qwen3_5` / `qwen3_5_text` checkpoint."""
    return (
        config.get("model_type") in (MODEL_TYPE, TEXT_MODEL_TYPE)
        or config.get("architectures") in ([ARCHITECTURE], [TEXT_ONLY_ARCHITECTURE])
    )


def is_text_only_config(config: dict) -> bool:
    """Return True when `config` describes a text-only `Qwen3_5ForCausalLM`."""
    architectures = config.get("architectures")
    return (
        architectures == [TEXT_ONLY_ARCHITECTURE]
        and not isinstance(config.get("vision_config"), dict)
    )


def is_clef_checkpoint(source: Path) -> bool:
    """Return True when `source` holds Clef decision head artifacts."""
    return (
        (source / JOINT_HEAD_CONFIG_NAME).is_file()
        or (source / JOINT_HEAD_WEIGHTS_NAME).is_file()
    )


def runtime_files_for_config(config: dict) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return `(required, optional)` runtime files for a Qwen3.5 config."""
    if is_text_only_config(config):
        return TEXT_ONLY_REQUIRED_RUNTIME_FILES, TEXT_ONLY_OPTIONAL_RUNTIME_FILES
    return RUNTIME_FILES, ()


def runtime_files_for_source(
    config: dict, source: Path
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return `(required, optional)` runtime files inspecting `source` for Clef and `processor_config.json`."""
    if is_text_only_config(config):
        return TEXT_ONLY_REQUIRED_RUNTIME_FILES, TEXT_ONLY_OPTIONAL_RUNTIME_FILES

    is_clef = is_clef_checkpoint(source)
    has_processor_cfg = (source / PROCESSOR_CONFIG_NAME).is_file()

    required: list[str] = ["config.json", "tokenizer.json", "tokenizer_config.json"]
    optional: list[str] = list(QWEN3_5_EXTRA_OPTIONAL_RUNTIME_FILES)

    if is_clef:
        required.extend((JOINT_HEAD_CONFIG_NAME, JOINT_HEAD_WEIGHTS_NAME))
        optional.extend(
            (GENERATION_CONFIG_NAME, CHAT_TEMPLATE_NAME, JOINT_SCHEMA_MODULE_NAME)
        )
    else:
        required.extend((GENERATION_CONFIG_NAME, CHAT_TEMPLATE_NAME))

    if has_processor_cfg:
        required.append(PROCESSOR_CONFIG_NAME)
        optional.extend((PREPROCESSOR_CONFIG_NAME, VIDEO_PREPROCESSOR_CONFIG_NAME))
    else:
        required.append(PREPROCESSOR_CONFIG_NAME)
        if is_clef:
            optional.append(VIDEO_PREPROCESSOR_CONFIG_NAME)
        else:
            required.append(VIDEO_PREPROCESSOR_CONFIG_NAME)

    return tuple(required), tuple(optional)


def expected_joint_head_tensor_shapes(
    *,
    hidden_size: int,
    width: int,
    routing_layers: int,
    layers: int,
    feedforward: int,
) -> dict[str, tuple[int, ...]]:
    """Derive the expected `JointSchemaHead` tensor names and shapes from config dimensions."""
    expected: dict[str, tuple[int, ...]] = {
        "hidden_norm.weight": (hidden_size,),
        "hidden_norm.bias": (hidden_size,),
        "memory_projection.weight": (width, hidden_size),
        "question_projection.weight": (width, hidden_size),
        "option_question_projection.weight": (width, hidden_size),
        "global_projection.weight": (width, hidden_size),
        "option_context_projection.weight": (width, hidden_size),
        "option_lexical_projection.weight": (width, hidden_size),
        "type_embedding.weight": (3, width),
        "option_summary_norm.weight": (width,),
        "option_summary_norm.bias": (width,),
        "field_norm.weight": (width,),
        "field_norm.bias": (width,),
        "option_norm.weight": (width,),
        "option_norm.bias": (width,),
        "residual_scorer.0.weight": (width, width * 4),
        "residual_scorer.0.bias": (width,),
        "residual_scorer.3.weight": (1, width),
        "residual_scorer.3.bias": (1,),
        "prior_logit_scale": (),
        "joint_logit_scale": (),
        "residual_gate": (),
    }
    for idx in range(routing_layers):
        prefix = f"evidence_layers.{idx}"
        expected.update(
            {
                f"{prefix}.query_norm.weight": (width,),
                f"{prefix}.query_norm.bias": (width,),
                f"{prefix}.memory_norm.weight": (width,),
                f"{prefix}.memory_norm.bias": (width,),
                f"{prefix}.attention.in_proj_weight": (3 * width, width),
                f"{prefix}.attention.in_proj_bias": (3 * width,),
                f"{prefix}.attention.out_proj.weight": (width, width),
                f"{prefix}.attention.out_proj.bias": (width,),
                f"{prefix}.feedforward_norm.weight": (width,),
                f"{prefix}.feedforward_norm.bias": (width,),
                f"{prefix}.feedforward.0.weight": (feedforward, width),
                f"{prefix}.feedforward.0.bias": (feedforward,),
                f"{prefix}.feedforward.3.weight": (width, feedforward),
                f"{prefix}.feedforward.3.bias": (width,),
            }
        )
    for idx in range(layers):
        prefix = f"layers.{idx}"
        expected.update(
            {
                f"{prefix}.self_attn.in_proj_weight": (3 * width, width),
                f"{prefix}.self_attn.in_proj_bias": (3 * width,),
                f"{prefix}.self_attn.out_proj.weight": (width, width),
                f"{prefix}.self_attn.out_proj.bias": (width,),
                f"{prefix}.multihead_attn.in_proj_weight": (3 * width, width),
                f"{prefix}.multihead_attn.in_proj_bias": (3 * width,),
                f"{prefix}.multihead_attn.out_proj.weight": (width, width),
                f"{prefix}.multihead_attn.out_proj.bias": (width,),
                f"{prefix}.linear1.weight": (feedforward, width),
                f"{prefix}.linear1.bias": (feedforward,),
                f"{prefix}.linear2.weight": (width, feedforward),
                f"{prefix}.linear2.bias": (width,),
                f"{prefix}.norm1.weight": (width,),
                f"{prefix}.norm1.bias": (width,),
                f"{prefix}.norm2.weight": (width,),
                f"{prefix}.norm2.bias": (width,),
                f"{prefix}.norm3.weight": (width,),
                f"{prefix}.norm3.bias": (width,),
            }
        )
    return expected


def validate_qwen3_5_config(document: dict) -> None:
    """Validate a Qwen3.5 / Qwen3.8 `config.json` document."""
    architectures = document.get("architectures")
    if architectures == [ARCHITECTURE]:
        if document.get("model_type") != MODEL_TYPE:
            raise ConfigError(
                f"model_type is {document.get('model_type')!r}; expected "
                f"{MODEL_TYPE!r}"
            )
        text = document.get("text_config")
        if not isinstance(text, dict):
            raise ConfigError("text_config is missing")
        if text.get("model_type") != TEXT_MODEL_TYPE:
            raise ConfigError(
                f"text_config.model_type is {text.get('model_type')!r}; expected "
                f"{TEXT_MODEL_TYPE!r}"
            )
        vision = document.get("vision_config")
        if not isinstance(vision, dict):
            raise ConfigError("vision_config is missing")
        if vision.get("model_type") not in VISION_MODEL_TYPES:
            raise ConfigError(
                f"vision_config.model_type is {vision.get('model_type')!r}; "
                f"this converter serves only {VISION_MODEL_TYPES!r}"
            )
        for field in REQUIRED_TEXT_FIELDS:
            if field not in text:
                raise ConfigError(f"text_config.{field} is missing")
        return

    top_model_type = document.get("model_type")
    if top_model_type not in (TEXT_MODEL_TYPE, MODEL_TYPE):
        raise ConfigError(
            f"model_type is {top_model_type!r}; expected "
            f"{TEXT_MODEL_TYPE!r} or {MODEL_TYPE!r}"
        )
    text = text_config_of(document)
    text_mt = text.get("model_type", top_model_type)
    if text_mt not in (TEXT_MODEL_TYPE, MODEL_TYPE):
        raise ConfigError(
            f"text_config.model_type is {text_mt!r}; expected "
            f"{TEXT_MODEL_TYPE!r}"
        )
    vision = document.get("vision_config")
    if vision is not None:
        if (
            not isinstance(vision, dict)
            or vision.get("model_type") not in VISION_MODEL_TYPES
        ):
            raise ConfigError(
                f"vision_config.model_type is "
                f"{vision.get('model_type') if isinstance(vision, dict) else vision!r}; "
                f"this converter serves only {VISION_MODEL_TYPES!r}"
            )
    for field in REQUIRED_TEXT_FIELDS:
        if field not in text:
            raise ConfigError(f"text_config.{field} is missing")


def _gates_rules(bits: int | None) -> list[PrecisionRule]:
    """Rules for Qwen3.5 embeddings and GDN decay/update gates."""
    return [
        PrecisionRule("model.language_model.embed_tokens.weight", bits),
        PrecisionRule("model.embed_tokens.weight", bits),
        PrecisionRule(
            "model.language_model.layers.*.linear_attn.in_proj_a.weight", bits
        ),
        PrecisionRule(
            "model.language_model.layers.*.linear_attn.in_proj_b.weight", bits
        ),
        PrecisionRule("model.layers.*.linear_attn.in_proj_a.weight", bits),
        PrecisionRule("model.layers.*.linear_attn.in_proj_b.weight", bits),
    ]


def _boundary_and_gate_rules(bits: int | None) -> list[PrecisionRule]:
    """Rules for embeddings, output head, and GDN decay/update gates."""
    return [
        *_gates_rules(bits),
        PrecisionRule("lm_head.weight", bits),
    ]


def _linear_attention_trunk_rules(bits: int | None) -> list[PrecisionRule]:
    """Rules for linear-attention QKV/Z/out projections."""
    return [
        PrecisionRule(
            "model.language_model.layers.*.linear_attn.in_proj_qkv.weight", bits
        ),
        PrecisionRule(
            "model.language_model.layers.*.linear_attn.in_proj_z.weight", bits
        ),
        PrecisionRule(
            "model.language_model.layers.*.linear_attn.out_proj.weight", bits
        ),
        PrecisionRule("model.layers.*.linear_attn.in_proj_qkv.weight", bits),
        PrecisionRule("model.layers.*.linear_attn.in_proj_z.weight", bits),
        PrecisionRule("model.layers.*.linear_attn.out_proj.weight", bits),
    ]


def _attention_rules(bits: int | None) -> list[PrecisionRule]:
    """Rules for full self-attention projections (including optional MTP head)."""
    return [
        PrecisionRule(
            "model.language_model.layers.*.self_attn.*_proj.weight", bits
        ),
        PrecisionRule("model.layers.*.self_attn.*_proj.weight", bits),
        PrecisionRule("mtp.layers.*.self_attn.*_proj.weight", bits),
        PrecisionRule("mtp.fc.weight", bits),
    ]


def _boundary_mlp_and_gdn_out_rules(
    bits: int | None, *, num_hidden_layers: int | None
) -> list[PrecisionRule]:
    """Rules for first/last MLP layers and GDN output projections."""
    rules: list[PrecisionRule] = [
        PrecisionRule(
            "model.language_model.layers.0.mlp.*_proj.weight", bits
        ),
        PrecisionRule("model.layers.0.mlp.*_proj.weight", bits),
        PrecisionRule(
            "model.language_model.layers.*.linear_attn.out_proj.weight", bits
        ),
        PrecisionRule("model.layers.*.linear_attn.out_proj.weight", bits),
    ]
    if num_hidden_layers is not None and num_hidden_layers > 0:
        last = num_hidden_layers - 1
        rules.append(
            PrecisionRule(
                f"model.language_model.layers.{last}.mlp.*_proj.weight", bits
            )
        )
        rules.append(
            PrecisionRule(f"model.layers.{last}.mlp.*_proj.weight", bits)
        )
    return rules


def build_dynamic_preset_rules(
    preset: str, num_hidden_layers: int | None = None
) -> tuple[int, tuple[PrecisionRule, ...]]:
    """Return `(base_bits, rules)` for a Qwen3.5 dynamic precision preset."""
    if preset == "q4-dynamic":
        # Unsloth-Dynamic-aligned mixed precision on top of Q4G64.
        rules = [
            *_boundary_and_gate_rules(8),
            *_attention_rules(6),
            *_boundary_mlp_and_gdn_out_rules(
                6, num_hidden_layers=num_hidden_layers
            ),
        ]
        return 4, tuple(rules)

    if preset == "q5-dynamic":
        # Mixed precision on top of Q5G64: 8-bit boundary/gates/attention, 6-bit out_proj & first/last MLP.
        rules = [
            *_boundary_and_gate_rules(8),
            *_attention_rules(8),
            *_boundary_mlp_and_gdn_out_rules(
                6, num_hidden_layers=num_hidden_layers
            ),
        ]
        return 5, tuple(rules)

    if preset == "q6-dynamic":
        # Mixed precision on top of Q6G64: 8-bit boundary/gates/attention/out_proj & first/last MLP.
        rules = [
            *_boundary_and_gate_rules(8),
            *_attention_rules(8),
            *_boundary_mlp_and_gdn_out_rules(
                8, num_hidden_layers=num_hidden_layers
            ),
        ]
        return 6, tuple(rules)

    # `q8-dynamic`: near-lossless Q8G64 with unquantized BF16 embeddings, head, and GDN gates.
    return 8, tuple(_boundary_and_gate_rules(None))


def build_preserve_sensitive_rules(tier: str) -> tuple[PrecisionRule, ...]:
    """Return BF16 (`bits=None`) rules for a dense Qwen3.5 `--preserve-sensitive` tier."""
    if tier == "gates":
        return tuple(_gates_rules(None))
    if tier == "sensitive":
        return tuple(_boundary_and_gate_rules(None))
    if tier == "trunk":
        return tuple(
            [
                *_boundary_and_gate_rules(None),
                *_attention_rules(None),
                *_linear_attention_trunk_rules(None),
            ]
        )
    if tier == "non-expert":
        raise ValueError(
            "--preserve-sensitive non-expert is refused on dense model 'qwen3_5' "
            "because it has no routed experts and would emit zero quantized projections; "
            "use one of: gates, sensitive, trunk"
        )
    raise ValueError(
        f"unknown --preserve-sensitive tier '{tier}'; "
        f"expected one of {', '.join(PRESERVE_SENSITIVE_TIERS)}"
    )


def _transform_targets(key: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatchcase(key, pattern) for pattern in patterns)


def _expected_transform_counts(
    text_config: dict, *, kept_mtp_layers: int = 0
) -> tuple[int, int]:
    """Derive the transform target counts from the layer classes."""
    linear, full = linear_and_full_layers(text_config)
    total = linear + full
    mtp_norms = (4 * kept_mtp_layers + 3) if kept_mtp_layers > 0 else 0
    return 2 * total + 2 * full + 1 + mtp_norms, linear


def _check_transform_counts(
    keys: tuple[str, ...],
    expected_norms: int,
    expected_convs: int,
    *,
    text_only_keys: bool = False,
    include_mtp_norms: bool = False,
) -> tuple[dict, ...]:
    """Check the transform target counts against the real key set."""
    norm_patterns = (
        TEXT_ONLY_NORM_OFFSET_TARGETS if text_only_keys else NORM_OFFSET_TARGETS
    )
    if include_mtp_norms:
        norm_patterns = norm_patterns + MTP_EXTRA_NORM_OFFSET_TARGETS
    conv_patterns = (
        TEXT_ONLY_CONV_TRANSPOSE_TARGETS
        if text_only_keys
        else CONV_TRANSPOSE_TARGETS
    )
    norm_keys = tuple(
        key
        for key in keys
        if _transform_targets(key, norm_patterns)
        and not key.endswith(".linear_attn.norm.weight")
    )
    conv_keys = tuple(
        key for key in keys if _transform_targets(key, conv_patterns)
    )
    if len(norm_keys) != expected_norms:
        raise ProfileError(
            f"the norm-offset transform names {len(norm_keys)} keys, against "
            f"the {expected_norms} the configuration implies"
        )
    if len(conv_keys) != expected_convs:
        raise ProfileError(
            f"the conv1d transpose names {len(conv_keys)} keys, against the "
            f"{expected_convs} the configuration implies"
        )
    return (
        {
            "name": "norm_offset",
            "operation": "add",
            "value": 1.0,
            "stage": "load",
            "reason": (
                "the reference conversion stores norm weights one greater "
                "than the source; the source is stored verbatim"
            ),
            "targets": list(norm_patterns),
            "target_count": len(norm_keys),
        },
        {
            "name": "conv1d_axes",
            "operation": "transpose",
            "stage": "load",
            "axes": [0, 2, 1],
            "stored_shape": [10240, 1, 4],
            "target_shape": [10240, 4, 1],
            "reason": (
                "the reference stores the convolution as [10240, 4, 1]; "
                "the source shape is stored verbatim"
            ),
            "targets": list(conv_patterns),
            "target_count": len(conv_keys),
        },
    )


def build_qwen3_5_profile(
    config: dict,
    metadata: dict,
    weight_map: dict,
    *,
    alignment: int,
    classification: Any,
    runtime_files: tuple[str, ...],
    speculator: dict | None,
    drafter: dict | None,
    mtp: dict | None,
    preserve_sensitive: str | None = None,
) -> dict:
    """Build the CF-13 model profile for a `qwen3_5` / `qwen3_5_text` checkpoint."""
    text = text_config_of(config)
    vision = config.get("vision_config")
    linear_layers, full_layers = linear_and_full_layers(text)
    loaded_keys = tuple(classification.quantized) + tuple(classification.preserved)
    has_kept_mtp = any(key.startswith("mtp.") for key in loaded_keys)
    kept_mtp_layers = int(text.get("mtp_num_hidden_layers") or 0) if has_kept_mtp else 0
    if has_kept_mtp and kept_mtp_layers == 0:
        kept_mtp_layers = 1
    expected_norms, expected_convs = _expected_transform_counts(
        text, kept_mtp_layers=kept_mtp_layers
    )
    uses_text_only_keys = any(
        key == "model.norm.weight" or key.startswith("model.layers.")
        for key in loaded_keys
    )
    transforms = _check_transform_counts(
        loaded_keys,
        expected_norms,
        expected_convs,
        text_only_keys=uses_text_only_keys,
        include_mtp_norms=has_kept_mtp,
    )

    text_summary: dict = {
        "model_type": text.get("model_type", config["model_type"]),
        "num_hidden_layers": text["num_hidden_layers"],
        "linear_attention_layers": linear_layers,
        "full_attention_layers": full_layers,
        "hidden_size": text["hidden_size"],
        "intermediate_size": text["intermediate_size"],
        "num_attention_heads": text.get("num_attention_heads"),
        "num_key_value_heads": text.get("num_key_value_heads"),
        "head_dim": text.get("head_dim"),
        "vocab_size": text["vocab_size"],
        "tie_word_embeddings": text.get("tie_word_embeddings", False),
    }

    profile_doc = base_profile_doc(
        config,
        metadata,
        weight_map,
        crate_path=CRATE_PATH,
        text_summary=text_summary,
        alignment=alignment,
        classification=classification,
        runtime_files=runtime_files,
        one_time_transforms=transforms,
        speculator=speculator,
        drafter=drafter,
        mtp=mtp,
        preserve_sensitive=preserve_sensitive,
    )

    if isinstance(vision, dict):
        profile_doc["vision_config"] = {
            "model_type": vision["model_type"],
            "depth": vision["depth"],
            "hidden_size": vision["hidden_size"],
            "intermediate_size": vision["intermediate_size"],
            "out_hidden_size": vision["out_hidden_size"],
            "patch_size": vision["patch_size"],
            "temporal_patch_size": vision["temporal_patch_size"],
            "spatial_merge_size": vision["spatial_merge_size"],
        }

    return profile_doc


ADAPTER = ModelAdapter(
    name="qwen3_5",
    model_type=MODEL_TYPE,
    model_types=(MODEL_TYPE, TEXT_MODEL_TYPE),
    architectures=(ARCHITECTURE, TEXT_ONLY_ARCHITECTURE),
    crate_path=CRATE_PATH,
    manifest_path=MANIFEST_PATH,
    quantized_classes=QUANTIZED_CLASSES,
    allows_manifest_exclude=False,
    build_dynamic_preset_rules=build_dynamic_preset_rules,
    build_preserve_sensitive_rules=build_preserve_sensitive_rules,
    validate_config=validate_qwen3_5_config,
    build_profile=build_qwen3_5_profile,
    runtime_files_for_config=runtime_files_for_config,
    runtime_files_for_source=runtime_files_for_source,
    supports_hadamard=True,
    supports_awq=True,
    supports_mtp=True,
    uses_text_only_manifest=is_text_only_config,
    card_preserved_items=("`A_log`", "`dt_bias`", "`conv1d`"),
    include_mlx_framework_tag=True,
)
