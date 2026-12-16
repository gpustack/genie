"""Inkling-2-Mini (`inkling2_loop`) model adapter."""

from __future__ import annotations

from typing import Any

from . import (
    CONVERT_ROOT,
    PRESERVE_SENSITIVE_TIERS,
    ConfigError,
    ModelAdapter,
    PrecisionRule,
    base_profile_doc,
    text_config_of,
)

INKLING2_ARCHITECTURE = "Inkling2LoopForConditionalGeneration"
INKLING2_MODEL_TYPE = "inkling2_loop"
INKLING2_CRATE_PATH = "crates/models/inkling2"

INKLING2_MANIFEST_PATH = CONVERT_ROOT / "manifest_inkling2.toml"
INKLING2_QUANTIZED_CLASSES = (
    "moe_expert_projection",
    "attention_projection",
    "embedding_and_head",
)

INKLING2_REQUIRED_TEXT_FIELDS = (
    "num_hidden_layers",
    "hidden_size",
    "intermediate_size",
    "vocab_size",
    "n_routed_experts",
    "num_experts_per_tok",
)

# Runtime files for `inkling2_loop` checkpoints (config required; tokenizer/vision files optional).
INKLING2_REQUIRED_RUNTIME_FILES = ("config.json",)
INKLING2_OPTIONAL_RUNTIME_FILES = (
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "tokenizer.model",
    "vocab.json",
    "merges.txt",
)


def is_inkling2_config(config: dict) -> bool:
    """Return True when `config` describes an `inkling2_loop` checkpoint."""
    return (
        config.get("model_type") == INKLING2_MODEL_TYPE
        or config.get("architectures") == [INKLING2_ARCHITECTURE]
    )


def runtime_files_for_config(config: dict) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return `(required, optional)` runtime files for an Inkling2 config."""
    del config
    return INKLING2_REQUIRED_RUNTIME_FILES, INKLING2_OPTIONAL_RUNTIME_FILES


def validate_inkling2_config(document: dict) -> None:
    """Validate an `inkling2_loop` `config.json` document."""
    if document.get("model_type") != INKLING2_MODEL_TYPE:
        raise ConfigError(
            f"model_type is {document.get('model_type')!r}; expected "
            f"{INKLING2_MODEL_TYPE!r}"
        )
    text = text_config_of(document)
    for field in INKLING2_REQUIRED_TEXT_FIELDS:
        if field not in text:
            raise ConfigError(f"text_config.{field} is missing")
    local_ids = text.get("local_layer_ids")
    if local_ids is not None:
        num_layers = text["num_hidden_layers"]
        if not isinstance(local_ids, list) or not all(
            isinstance(idx, int)
            and not isinstance(idx, bool)
            and 0 <= idx < num_layers
            for idx in local_ids
        ):
            raise ConfigError(
                "text_config.local_layer_ids must be a list of valid layer indices"
            )


def _embed_rules(bits: int | None) -> list[PrecisionRule]:
    """Rules for Inkling-2-Mini embeddings."""
    return [
        PrecisionRule("model.llm.embed.weight", bits),
        PrecisionRule("model.llm.embed_tokens.weight", bits),
    ]


def _boundary_rules(bits: int | None) -> list[PrecisionRule]:
    """Rules for Inkling-2-Mini embeddings and output head."""
    return [
        *_embed_rules(bits),
        PrecisionRule("model.llm.unembed.weight", bits),
        PrecisionRule("lm_head.weight", bits),
    ]


def _gates_rules(bits: int | None) -> list[PrecisionRule]:
    """Rules for Inkling-2-Mini embeddings and attention gate projections."""
    return [
        *_embed_rules(bits),
        PrecisionRule("model.llm.layers.*.attn.gate_attn.weight", bits),
    ]


def _attention_rules(bits: int | None) -> list[PrecisionRule]:
    """Rules for Inkling-2-Mini attention projections."""
    return [
        PrecisionRule("model.llm.layers.*.attn.wq_du.weight", bits),
        PrecisionRule("model.llm.layers.*.attn.wk_dv.weight", bits),
        PrecisionRule("model.llm.layers.*.attn.wv_dv.weight", bits),
        PrecisionRule("model.llm.layers.*.attn.wo_ud.weight", bits),
        PrecisionRule("model.llm.layers.*.attn.wr_du.weight", bits),
        PrecisionRule("model.llm.layers.*.attn.gate_attn.weight", bits),
    ]


def build_dynamic_preset_rules(
    preset: str, num_hidden_layers: int | None = None
) -> tuple[int, tuple[PrecisionRule, ...]]:
    """Return `(base_bits, rules)` for an Inkling2 dynamic precision preset."""
    del num_hidden_layers
    if preset == "q4-dynamic":
        # MoE experts at Q4G64; attention projections at Q6G64; embed/unembed at Q8G64.
        rules = [
            *_boundary_rules(8),
            *_attention_rules(6),
        ]
        return 4, tuple(rules)
    if preset == "q5-dynamic":
        # MoE experts at Q5G64; attention projections & embed/unembed at Q8G64.
        rules = [
            *_boundary_rules(8),
            *_attention_rules(8),
        ]
        return 5, tuple(rules)
    if preset == "q6-dynamic":
        # MoE experts at Q6G64; attention projections & embed/unembed at Q8G64.
        rules = [
            *_boundary_rules(8),
            *_attention_rules(8),
        ]
        return 6, tuple(rules)
    # `q8-dynamic`: MoE experts & attention at Q8G64; embed/unembed in BF16.
    return 8, tuple(_boundary_rules(None))


def build_preserve_sensitive_rules(tier: str) -> tuple[PrecisionRule, ...]:
    """Return BF16 (`bits=None`) rules for an Inkling2 `--preserve-sensitive` tier."""
    if tier == "gates":
        return tuple(_gates_rules(None))
    if tier == "sensitive":
        return tuple(
            [
                *_boundary_rules(None),
                PrecisionRule("model.llm.layers.*.attn.gate_attn.weight", None),
            ]
        )
    if tier == "trunk":
        return tuple([*_embed_rules(None), *_attention_rules(None)])
    if tier == "non-expert":
        return tuple([*_boundary_rules(None), *_attention_rules(None)])
    raise ValueError(
        f"unknown --preserve-sensitive tier '{tier}'; "
        f"expected one of {', '.join(PRESERVE_SENSITIVE_TIERS)}"
    )


def build_inkling2_profile(
    config: dict,
    metadata: dict,
    weight_map: dict,
    *,
    alignment: int,
    classification: Any,
    runtime_files: tuple[str, ...],
    speculator: dict | None,
    drafter: dict | None,
    mtp: dict | None = None,
    preserve_sensitive: str | None = None,
) -> dict:
    """Build the model profile for an `inkling2_loop` checkpoint."""
    del mtp
    text = text_config_of(config)
    num_layers = int(text["num_hidden_layers"])
    local_ids = text.get("local_layer_ids")
    if isinstance(local_ids, list):
        local_count = len(set(local_ids))
        global_count = num_layers - local_count
    else:
        global_count = len(range(5, num_layers, 6))
        local_count = num_layers - global_count

    loop_cfg = text.get("loop_config")
    if not isinstance(loop_cfg, dict):
        loop_cfg = {
            k: text[k]
            for k in ("core_start", "core_end", "num_passes", "gate_rank")
            if k in text
        }

    text_summary: dict = {
        "model_type": text.get("model_type", config["model_type"]),
        "num_hidden_layers": num_layers,
        "local_attention_layers": local_count,
        "global_attention_layers": global_count,
        "hidden_size": text["hidden_size"],
        "intermediate_size": text["intermediate_size"],
        "n_routed_experts": text["n_routed_experts"],
        "num_experts_per_tok": text["num_experts_per_tok"],
        "num_attention_heads": text.get("num_attention_heads"),
        "num_key_value_heads": text.get("num_key_value_heads"),
        "head_dim": text.get("head_dim"),
        "vocab_size": text["vocab_size"],
        "tie_word_embeddings": text.get("tie_word_embeddings", False),
    }
    if loop_cfg:
        text_summary["loop_config"] = dict(loop_cfg)

    profile_doc = base_profile_doc(
        config,
        metadata,
        weight_map,
        crate_path=INKLING2_CRATE_PATH,
        text_summary=text_summary,
        alignment=alignment,
        classification=classification,
        runtime_files=runtime_files,
        speculator=speculator,
        drafter=drafter,
        preserve_sensitive=preserve_sensitive,
    )

    vision = config.get("vision_config")
    if isinstance(vision, dict):
        profile_doc["vision_config"] = dict(vision)
    return profile_doc


ADAPTER = ModelAdapter(
    name="inkling2",
    model_type=INKLING2_MODEL_TYPE,
    model_types=(INKLING2_MODEL_TYPE,),
    architectures=(INKLING2_ARCHITECTURE,),
    crate_path=INKLING2_CRATE_PATH,
    manifest_path=INKLING2_MANIFEST_PATH,
    quantized_classes=INKLING2_QUANTIZED_CLASSES,
    allows_manifest_exclude=True,
    build_dynamic_preset_rules=build_dynamic_preset_rules,
    build_preserve_sensitive_rules=build_preserve_sensitive_rules,
    validate_config=validate_inkling2_config,
    build_profile=build_inkling2_profile,
    runtime_files_for_config=runtime_files_for_config,
    supports_hadamard=False,
    supports_awq=False,
    supports_mtp=False,
    mtp_unsupported_reason=f"unsupported architecture ({INKLING2_MODEL_TYPE})",
    card_preserved_items=("routers", "loop controllers", "short convolutions"),
    include_mlx_framework_tag=True,
)
