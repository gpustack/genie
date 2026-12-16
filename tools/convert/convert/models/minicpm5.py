"""MiniCPM5 sparse-MoE (`minicpm5_moe`) model adapter."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..reader import HeaderEntry, SourceHeader
from . import (
    CONVERT_ROOT,
    PRESERVE_SENSITIVE_TIERS,
    ConfigError,
    DiscoveredSources,
    ModelAdapter,
    PrecisionRule,
    base_profile_doc,
    text_config_of,
)

MINICPM5_ARCHITECTURE = "MiniCPM5MoEForCausalLM"
MINICPM5_MODEL_TYPE = "minicpm5_moe"
MINICPM5_CRATE_PATH = "crates/models/minicpm5"

MINICPM5_MANIFEST_PATH = CONVERT_ROOT / "manifest_minicpm5.toml"
MINICPM5_QUANTIZED_CLASSES = (
    "moe_expert_projection",
    "dense_mlp_projection",
    "shared_expert_projection",
    "attention_projection",
    "embedding_and_head",
)

MINICPM5_REQUIRED_TEXT_FIELDS = (
    "num_hidden_layers",
    "hidden_size",
    "intermediate_size",
    "moe_intermediate_size",
    "vocab_size",
    "num_attention_heads",
    "num_key_value_heads",
    "n_routed_experts",
    "num_experts_per_tok",
)

# Runtime files for `minicpm5_moe` checkpoints (text-only; config required, tokenizer/template optional).
MINICPM5_REQUIRED_RUNTIME_FILES = ("config.json",)
MINICPM5_OPTIONAL_RUNTIME_FILES = (
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
)

_EXPERT_PROJS = ("gate_proj", "up_proj", "down_proj")


@dataclass(frozen=True)
class StackedExpertSpec:
    """One 3D `switch_mlp` tensor assembled streamingly from unstacked 2D experts."""

    stacked_key: str
    dtype: str
    shape: tuple[int, int, int]
    nbytes: int
    host_shard: str
    sources: tuple[tuple[Path, SourceHeader, HeaderEntry], ...]


def parse_unstacked_expert_key(key: str) -> tuple[int, int, str] | None:
    """Parse `model.layers.{layer}.mlp.experts.{eid}.{proj}.weight` without regex."""
    parts = key.split(".")
    if (
        len(parts) == 8
        and parts[0] == "model"
        and parts[1] == "layers"
        and parts[3] == "mlp"
        and parts[4] == "experts"
        and parts[6] in _EXPERT_PROJS
        and parts[7] == "weight"
        and parts[2].isdigit()
        and parts[5].isdigit()
    ):
        return int(parts[2]), int(parts[5]), parts[6]
    return None


def discover_stacked_experts(
    source: Path,
    weight_map: dict[str, str],
    headers: dict[str, SourceHeader],
    config: dict,
    *,
    error_cls: type[Exception] = ValueError,
) -> tuple[dict[str, StackedExpertSpec], set[str]]:
    """Group unstacked `model.layers.{i}.mlp.experts.{e}.{proj}.weight` keys into 3D specs."""
    grouped: dict[tuple[int, str], dict[int, tuple[str, str]]] = {}
    raw_keys: set[str] = set()
    for key, shard_name in weight_map.items():
        parsed = parse_unstacked_expert_key(key)
        if parsed is None:
            continue
        layer_idx, expert_idx, proj = parsed
        grouped.setdefault((layer_idx, proj), {})[expert_idx] = (key, shard_name)
        raw_keys.add(key)

    if not grouped:
        return {}, set()

    text = text_config_of(config)
    expected_experts = int(text["n_routed_experts"])
    specs: dict[str, StackedExpertSpec] = {}
    for (layer_idx, proj), by_eid in sorted(grouped.items()):
        stacked_key = f"model.layers.{layer_idx}.mlp.switch_mlp.{proj}.weight"
        if stacked_key in weight_map:
            raise error_cls(
                f"checkpoint contains both unstacked experts and stacked '{stacked_key}'"
            )
        missing = [e for e in range(expected_experts) if e not in by_eid]
        if missing:
            raise error_cls(
                f"layer {layer_idx} {proj}: missing expert index {missing[0]} "
                f"(expected 0..{expected_experts - 1})"
            )
        extra = [e for e in by_eid if e < 0 or e >= expected_experts]
        if extra:
            raise error_cls(
                f"layer {layer_idx} {proj}: unexpected expert index {extra[0]} "
                f"(n_routed_experts={expected_experts})"
            )

        sources: list[tuple[Path, SourceHeader, HeaderEntry]] = []
        common_dtype: str | None = None
        common_shape: tuple[int, int] | None = None
        total_bytes = 0
        host_shard = by_eid[0][1]
        for eid in range(expected_experts):
            exp_key, shard_name = by_eid[eid]
            header = headers[shard_name]
            entry = header.entry(exp_key)
            if entry.dtype not in ("BF16", "F32"):
                raise error_cls(
                    f"'{exp_key}': unstacked expert dtype '{entry.dtype}' is unsupported; "
                    "expected BF16 or F32"
                )
            if len(entry.shape) != 2:
                raise error_cls(
                    f"'{exp_key}': expected 2D expert weight, got shape {list(entry.shape)}"
                )
            if common_dtype is None:
                common_dtype = entry.dtype
                common_shape = (entry.shape[0], entry.shape[1])
            else:
                if entry.dtype != common_dtype:
                    raise error_cls(
                        f"'{exp_key}': dtype '{entry.dtype}' disagrees with expert 0 dtype '{common_dtype}'"
                    )
                if entry.shape != common_shape:
                    raise error_cls(
                        f"'{exp_key}': shape {list(entry.shape)} disagrees with expert 0 shape {list(common_shape)}"
                    )
            sources.append((source / shard_name, header, entry))
            total_bytes += entry.nbytes

        assert common_dtype is not None and common_shape is not None
        specs[stacked_key] = StackedExpertSpec(
            stacked_key=stacked_key,
            dtype=common_dtype,
            shape=(expected_experts, common_shape[0], common_shape[1]),
            nbytes=total_bytes,
            host_shard=host_shard,
            sources=tuple(sources),
        )

    return specs, raw_keys


def discover_sources(
    source: Path,
    weight_map: dict[str, str],
    headers: dict[str, SourceHeader],
    config: dict,
    *,
    error_cls: type[Exception] = ValueError,
) -> DiscoveredSources:
    """Discover streamingly-stacked unstacked experts for MiniCPM5 checkpoints."""
    stacked_specs, raw_keys = discover_stacked_experts(
        source, weight_map, headers, config, error_cls=error_cls
    )
    return DiscoveredSources(
        stacked_experts=stacked_specs,
        unstacked_raw_keys=frozenset(raw_keys),
    )


def is_minicpm5_config(config: dict) -> bool:
    """Return True when `config` describes a `minicpm5_moe` checkpoint."""
    return (
        config.get("model_type") == MINICPM5_MODEL_TYPE
        or config.get("architectures") == [MINICPM5_ARCHITECTURE]
    )


def runtime_files_for_config(config: dict) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return `(required, optional)` runtime files for a MiniCPM5 config."""
    del config
    return MINICPM5_REQUIRED_RUNTIME_FILES, MINICPM5_OPTIONAL_RUNTIME_FILES


def validate_minicpm5_config(document: dict) -> None:
    """Validate a `minicpm5_moe` `config.json` document."""
    if document.get("model_type") != MINICPM5_MODEL_TYPE:
        raise ConfigError(
            f"model_type is {document.get('model_type')!r}; expected "
            f"{MINICPM5_MODEL_TYPE!r}"
        )
    text = text_config_of(document)
    for field in MINICPM5_REQUIRED_TEXT_FIELDS:
        if field not in text:
            raise ConfigError(f"text_config.{field} is missing")
    if text.get("hidden_act", "silu") != "silu":
        raise ConfigError(
            f"hidden_act is {text.get('hidden_act')!r}; minicpm5_moe requires 'silu'"
        )


def _boundary_rules(bits: int | None) -> list[PrecisionRule]:
    """Rules for MiniCPM5 embeddings and lm_head."""
    return [
        PrecisionRule("model.embed_tokens.weight", bits),
        PrecisionRule("lm_head.weight", bits),
    ]


def _promoted_rules(bits: int | None) -> list[PrecisionRule]:
    """Rules promoting MiniCPM5 dense MLP, attention, and shared experts."""
    return [
        PrecisionRule("model.layers.*.self_attn.*_proj.weight", bits),
        PrecisionRule("model.layers.*.mlp.gate_proj.weight", bits),
        PrecisionRule("model.layers.*.mlp.up_proj.weight", bits),
        PrecisionRule("model.layers.*.mlp.down_proj.weight", bits),
        PrecisionRule("model.layers.*.mlp.shared_experts.*_proj.weight", bits),
    ]


def build_dynamic_preset_rules(
    preset: str, num_hidden_layers: int | None = None
) -> tuple[int, tuple[PrecisionRule, ...]]:
    """Return `(base_bits, rules)` for a MiniCPM5 dynamic precision preset."""
    del num_hidden_layers
    if preset == "q4-dynamic":
        # Routed experts at Q4G64; Layer 0 dense, attention, and shared experts
        # promoted to Q6G64; embed_tokens and lm_head kept in BF16.
        rules = [
            *_boundary_rules(None),
            *_promoted_rules(6),
        ]
        return 4, tuple(rules)
    if preset == "q5-dynamic":
        # Routed experts at Q5G64; dense, attention, shared experts at Q8G64;
        # embed_tokens and lm_head kept in BF16.
        rules = [
            *_boundary_rules(None),
            *_promoted_rules(8),
        ]
        return 5, tuple(rules)
    if preset == "q6-dynamic":
        # Routed experts at Q6G64; dense, attention, shared experts at Q8G64;
        # embed_tokens and lm_head kept in BF16.
        rules = [
            *_boundary_rules(None),
            *_promoted_rules(8),
        ]
        return 6, tuple(rules)
    # `q8-dynamic`: routed/shared/dense/attention at Q8G64; embed_tokens & lm_head in BF16.
    return 8, tuple(_boundary_rules(None))


def build_preserve_sensitive_rules(tier: str) -> tuple[PrecisionRule, ...]:
    """Return BF16 (`bits=None`) rules for a MiniCPM5 `--preserve-sensitive` tier."""
    if tier == "gates":
        return (PrecisionRule("model.embed_tokens.weight", None),)
    if tier == "sensitive":
        return tuple(_boundary_rules(None))
    if tier == "trunk":
        return tuple(
            [PrecisionRule("model.embed_tokens.weight", None), *_promoted_rules(None)]
        )
    if tier == "non-expert":
        return tuple([*_boundary_rules(None), *_promoted_rules(None)])
    raise ValueError(
        f"unknown --preserve-sensitive tier '{tier}'; "
        f"expected one of {', '.join(PRESERVE_SENSITIVE_TIERS)}"
    )


def build_minicpm5_profile(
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
    """Build the model profile for a `minicpm5_moe` checkpoint."""
    del mtp
    text = text_config_of(config)
    num_layers = int(text["num_hidden_layers"])
    dense_layers = int(text.get("first_k_dense_replace", 0))
    moe_layers = max(0, num_layers - dense_layers)
    text_summary: dict = {
        "model_type": text.get("model_type", config["model_type"]),
        "num_hidden_layers": num_layers,
        "dense_layers": dense_layers,
        "moe_layers": moe_layers,
        "hidden_size": text["hidden_size"],
        "intermediate_size": text["intermediate_size"],
        "moe_intermediate_size": text["moe_intermediate_size"],
        "n_routed_experts": text["n_routed_experts"],
        "n_shared_experts": text.get("n_shared_experts", 0),
        "num_experts_per_tok": text["num_experts_per_tok"],
        "routed_scaling_factor": text.get("routed_scaling_factor", 1.0),
        "use_gated_attention": bool(text.get("use_gated_attention", False)),
        "num_attention_heads": text["num_attention_heads"],
        "num_key_value_heads": text["num_key_value_heads"],
        "head_dim": text.get("head_dim"),
        "vocab_size": text["vocab_size"],
        "tie_word_embeddings": text.get("tie_word_embeddings", False),
    }

    return base_profile_doc(
        config,
        metadata,
        weight_map,
        crate_path=MINICPM5_CRATE_PATH,
        text_summary=text_summary,
        alignment=alignment,
        classification=classification,
        runtime_files=runtime_files,
        speculator=speculator,
        drafter=drafter,
        preserve_sensitive=preserve_sensitive,
    )


ADAPTER = ModelAdapter(
    name="minicpm5",
    model_type=MINICPM5_MODEL_TYPE,
    model_types=(MINICPM5_MODEL_TYPE,),
    architectures=(MINICPM5_ARCHITECTURE,),
    crate_path=MINICPM5_CRATE_PATH,
    manifest_path=MINICPM5_MANIFEST_PATH,
    quantized_classes=MINICPM5_QUANTIZED_CLASSES,
    allows_manifest_exclude=True,
    build_dynamic_preset_rules=build_dynamic_preset_rules,
    build_preserve_sensitive_rules=build_preserve_sensitive_rules,
    validate_config=validate_minicpm5_config,
    build_profile=build_minicpm5_profile,
    runtime_files_for_config=runtime_files_for_config,
    supports_hadamard=False,
    supports_awq=False,
    supports_mtp=False,
    mtp_unsupported_reason=f"unsupported architecture ({MINICPM5_MODEL_TYPE})",
    discover_sources=discover_sources,
    card_preserved_items=("MoE routers (`mlp.gate`, `e_score_correction_bias`)",),
    include_mlx_framework_tag=False,
)
