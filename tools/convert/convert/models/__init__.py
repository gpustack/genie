"""Per-architecture converter adapters and registry.

Mirrors Rust's `crates/models/<arch>/` layout so `drive.py`, `manifest.py`,
`profile.py`, `upload.py`, and `validate.py` dispatch symmetrically through
`ModelAdapter` instead of branching on model-specific flags.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .minicpm5 import StackedExpertSpec
    from .qwen4 import RowSliceSegment, VirtualTensorSpec

CONVERT_ROOT = Path(__file__).resolve().parent.parent.parent
PRESERVE_SENSITIVE_TIERS = ("gates", "sensitive", "trunk", "non-expert")

JOINT_HEAD_CONFIG_NAME = "joint_head_config.json"
JOINT_HEAD_WEIGHTS_NAME = "joint_head.safetensors"
JOINT_SCHEMA_MODULE_NAME = "joint_schema_model.py"
PROCESSOR_CONFIG_NAME = "processor_config.json"
PREPROCESSOR_CONFIG_NAME = "preprocessor_config.json"
VIDEO_PREPROCESSOR_CONFIG_NAME = "video_preprocessor_config.json"


def is_clef_checkpoint(source: Path) -> bool:
    """Return True when `source` holds Clef decision head artifacts."""
    return (
        (source / JOINT_HEAD_CONFIG_NAME).is_file()
        or (source / JOINT_HEAD_WEIGHTS_NAME).is_file()
    )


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


class ConfigError(Exception):
    """The model configuration names an unsupported architecture."""


class ProfileError(Exception):
    """A profile cannot be built from the configuration and index."""


@dataclass(frozen=True)
class PrecisionRule:
    """One per-tensor precision override rule (`bits=None` means BF16)."""

    pattern: str
    bits: int | None


@dataclass(frozen=True)
class Mxfp4PassthroughSpec:
    """One native OCP MXFP4 tensor pair (`U32` nibbles + `U8` UE8M0 scales) streamed losslessly."""

    weight_key: str
    scales_key: str
    shape_u32: tuple[int, ...]
    scales_shape: tuple[int, ...]
    weight_nbytes: int
    scales_nbytes: int
    host_shard: str
    weight_segments: tuple[RowSliceSegment, ...]
    scale_segments: tuple[RowSliceSegment, ...]


@dataclass(frozen=True)
class DiscoveredSources:
    """Optional architecture-synthesized source tensors discovered before planning."""

    stacked_experts: dict[str, StackedExpertSpec] = field(default_factory=dict)
    unstacked_raw_keys: frozenset[str] = frozenset()
    virtual_tensors: dict[str, VirtualTensorSpec] = field(default_factory=dict)
    mxfp4_passthrough: dict[str, Mxfp4PassthroughSpec] = field(default_factory=dict)


def text_config_of(config: dict) -> dict:
    """Return the text configuration sub-object (or top-level for text-only)."""
    nested = config.get("text_config")
    if isinstance(nested, dict):
        return nested
    return config


def linear_and_full_layers(text_config: dict) -> tuple[int, int]:
    """Count the layer classes from `layer_types`, read verbatim."""
    layer_types = text_config.get("layer_types")
    if not isinstance(layer_types, list) or not layer_types:
        raise ConfigError("text_config.layer_types is not a non-empty list")
    linear = sum(1 for kind in layer_types if kind == "linear_attention")
    full = sum(1 for kind in layer_types if kind == "full_attention")
    other = len(layer_types) - linear - full
    if other:
        raise ConfigError(
            f"text_config.layer_types holds {other} entries that are neither "
            "linear_attention nor full_attention"
        )
    if linear + full != text_config.get("num_hidden_layers"):
        raise ConfigError(
            f"layer_types holds {linear + full} entries against a declared "
            f"num_hidden_layers of {text_config.get('num_hidden_layers')}"
        )
    return linear, full


def base_profile_doc(
    config: dict,
    metadata: dict,
    weight_map: dict,
    *,
    crate_path: str,
    text_summary: dict,
    alignment: int,
    classification: Any,
    runtime_files: tuple[str, ...],
    one_time_transforms: tuple[dict, ...] = (),
    speculator: dict | None = None,
    drafter: dict | None = None,
    mtp: dict | None = None,
    preserve_sensitive: str | None = None,
) -> dict:
    """Build the common CF-13 profile document envelope shared across architectures."""
    profile_doc: dict = {
        "profile_version": 1,
        "architecture": config["architectures"][0],
        "model_type": config["model_type"],
        "crate_path": crate_path,
        "text_config": text_summary,
        "quantization": metadata["quantization"],
        "alignment": alignment,
        "manifest_sha256": metadata["manifest_sha256"],
        "shard_mapping": metadata["source_shards"],
        "excluded_keys": [
            key for key in classification.excluded if key not in weight_map
        ],
        "excluded_count": sum(
            1 for key in classification.excluded if key not in weight_map
        ),
        "one_time_transforms": one_time_transforms,
        "tensor_inventory": {
            "source_keys": classification.total,
            "quantized_modules": len(classification.quantized),
            "preserved_tensors": len(classification.preserved),
            "excluded_tensors": len(classification.excluded),
            "emitted_tensors": len(weight_map),
            "emitted_total_size": metadata["total_size"],
        },
        "runtime_files": list(runtime_files),
    }
    if speculator is not None:
        profile_doc["speculator"] = speculator
    if drafter is not None:
        profile_doc["drafter"] = drafter
    if mtp is not None:
        profile_doc["mtp"] = mtp
    effective_preserve = (
        preserve_sensitive
        if preserve_sensitive is not None
        else metadata.get("preserve_sensitive")
    )
    if effective_preserve is not None:
        profile_doc["preserve_sensitive"] = effective_preserve
    return profile_doc


def _always_false(_config: dict) -> bool:
    return False


def _no_discovered_sources(
    _source: Path,
    _weight_map: dict[str, str],
    _headers: dict[str, Any],
    _config: dict,
    *,
    error_cls: type[Exception] = ValueError,
) -> DiscoveredSources:
    del error_cls
    return DiscoveredSources()


def _identity_overrides(
    overrides: dict[str, dict[str, int] | bool] | None,
) -> dict[str, dict[str, int] | bool]:
    return dict(overrides) if overrides else {}


def _no_tensor_findings(_all_tensors: dict) -> list[tuple[str, str, str]]:
    return []


def _no_preserve_sensitive_rules(tier: str) -> tuple[PrecisionRule, ...]:
    raise ValueError(f"--preserve-sensitive '{tier}' is not implemented for this model")


def _identity_runtime_files(
    _source: Path, _out: Path, copied: tuple[str, ...]
) -> tuple[str, ...]:
    return copied


@dataclass(frozen=True)
class ModelAdapter:
    """Architecture-specific converter contract registered in `MODEL_ADAPTERS`."""

    name: str
    model_type: str
    model_types: tuple[str, ...]
    architectures: tuple[str, ...]
    crate_path: str
    manifest_path: Path
    quantized_classes: tuple[str, ...]
    allows_manifest_exclude: bool
    build_dynamic_preset_rules: Callable[
        [str, int | None], tuple[int, tuple[PrecisionRule, ...]]
    ]
    validate_config: Callable[[dict], None]
    build_profile: Callable[..., dict]
    runtime_files_for_config: Callable[
        [dict], tuple[tuple[str, ...], tuple[str, ...]]
    ]
    runtime_files_for_source: Callable[
        [dict, Path], tuple[tuple[str, ...], tuple[str, ...]]
    ] | None = None
    build_preserve_sensitive_rules: Callable[[str], tuple[PrecisionRule, ...]] = (
        _no_preserve_sensitive_rules
    )
    postprocess_runtime_files: Callable[
        [Path, Path, tuple[str, ...]], tuple[str, ...]
    ] = _identity_runtime_files
    supports_hadamard: bool = False
    supports_awq: bool = False
    supports_mtp: bool = False
    mtp_unsupported_reason: str = ""
    uses_text_only_manifest: Callable[[dict], bool] = _always_false
    discover_sources: Callable[..., DiscoveredSources] = _no_discovered_sources
    expand_config_overrides: Callable[
        [dict[str, dict[str, int] | bool] | None],
        dict[str, dict[str, int] | bool],
    ] = _identity_overrides
    override_mismatch_message: str = (
        "config.json per-module overrides disagree with index.json"
    )
    check_emitted_tensors: Callable[[dict], list[tuple[str, str, str]]] = (
        _no_tensor_findings
    )
    card_preserved_items: tuple[str, ...] = ("`A_log`", "`dt_bias`", "`conv1d`")
    include_mlx_framework_tag: bool = True
    validate_output: Callable[
        [Path, dict, dict[str, tuple[str, str, int, tuple[int, ...]]]],
        list[tuple[str, str, str]],
    ] | None = None
    default_source_repo: str | None = None
    default_license: str | None = None

    def matches_config(self, config: dict) -> bool:
        """Return True when `config` identifies this model architecture."""
        if not isinstance(config, dict):
            return False
        if config.get("model_type") in self.model_types:
            return True
        archs = config.get("architectures")
        return (
            isinstance(archs, list)
            and len(archs) == 1
            and archs[0] in self.architectures
        )

    def resolve_runtime_files(
        self, config: dict, source: Path | None = None
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Return `(required, optional)` runtime files for `config` and optional `source`."""
        if self.runtime_files_for_source is not None and source is not None:
            return self.runtime_files_for_source(config, source)
        return self.runtime_files_for_config(config)


from . import (  # noqa: E402
    clover,
    cohere_asr_v2,
    inkling2,
    minicpm5,
    mistral_large5,
    muse_glimmer,
    qwen3_5,
    qwen4,
)

QWEN3_5 = qwen3_5.ADAPTER
INKLING2 = inkling2.ADAPTER
MINICPM5 = minicpm5.ADAPTER
QWEN4 = qwen4.ADAPTER
CLOVER = clover.ADAPTER
COHERE_ASR_V2 = cohere_asr_v2.ADAPTER
MUSE_GLIMMER = muse_glimmer.ADAPTER
MISTRAL_LARGE5 = mistral_large5.ADAPTER

MODEL_ADAPTERS: tuple[ModelAdapter, ...] = (
    QWEN3_5,
    INKLING2,
    MINICPM5,
    QWEN4,
    CLOVER,
    COHERE_ASR_V2,
    MUSE_GLIMMER,
    MISTRAL_LARGE5,
)

SUPPORTED_ARCHITECTURES: tuple[str, ...] = tuple(
    arch for adapter in MODEL_ADAPTERS for arch in adapter.architectures
)

QUANTIZED_CLASSES_BY_MODEL_TYPE: dict[str, tuple[str, ...]] = {
    adapter.model_type: adapter.quantized_classes for adapter in MODEL_ADAPTERS
}


def unsupported_architecture_message(architectures: object) -> str:
    """Format the canonical refusal message for an unsupported `architectures` value."""
    listed = ", ".join(f"{[arch]!r}" for arch in SUPPORTED_ARCHITECTURES[:-1])
    return (
        f"architectures is {architectures!r}; this converter serves only "
        f"{listed}, or {[SUPPORTED_ARCHITECTURES[-1]]!r}"
    )


def resolve_model_adapter_by_architecture(architectures: object) -> ModelAdapter:
    """Resolve an adapter from a config's `architectures` field or raise `ConfigError`."""
    if isinstance(architectures, list) and len(architectures) == 1:
        target = architectures[0]
        for adapter in MODEL_ADAPTERS:
            if target in adapter.architectures:
                return adapter
    raise ConfigError(unsupported_architecture_message(architectures))


def resolve_model_adapter_by_type(model_type: str | None) -> ModelAdapter | None:
    """Resolve an adapter from a `model_type` string, or return `None` when unknown."""
    if not isinstance(model_type, str):
        return None
    for adapter in MODEL_ADAPTERS:
        if model_type in adapter.model_types:
            return adapter
    return None


def resolve_model_adapter(config: dict) -> ModelAdapter:
    """Resolve the `ModelAdapter` for a model configuration dict or raise `ConfigError`."""
    if not isinstance(config, dict):
        raise ConfigError(
            f"model configuration must be a JSON object, got {type(config).__name__}"
        )
    if "architectures" in config and config["architectures"] is not None:
        return resolve_model_adapter_by_architecture(config["architectures"])
    adapter = resolve_model_adapter_by_type(config.get("model_type"))
    if adapter is not None:
        return adapter
    raise ConfigError(
        f"unsupported model configuration (model_type={config.get('model_type')!r}); "
        + unsupported_architecture_message(config.get("architectures"))
    )


__all__ = [
    "CLOVER",
    "COHERE_ASR_V2",
    "CONVERT_ROOT",
    "ConfigError",
    "DiscoveredSources",
    "INKLING2",
    "JOINT_HEAD_CONFIG_NAME",
    "JOINT_HEAD_WEIGHTS_NAME",
    "JOINT_SCHEMA_MODULE_NAME",
    "MINICPM5",
    "MISTRAL_LARGE5",
    "MODEL_ADAPTERS",
    "MUSE_GLIMMER",
    "ModelAdapter",
    "Mxfp4PassthroughSpec",
    "PREPROCESSOR_CONFIG_NAME",
    "PRESERVE_SENSITIVE_TIERS",
    "PROCESSOR_CONFIG_NAME",
    "PrecisionRule",
    "ProfileError",
    "QUANTIZED_CLASSES_BY_MODEL_TYPE",
    "QWEN3_5",
    "QWEN4",
    "SUPPORTED_ARCHITECTURES",
    "VIDEO_PREPROCESSOR_CONFIG_NAME",
    "base_profile_doc",
    "expected_joint_head_tensor_shapes",
    "is_clef_checkpoint",
    "linear_and_full_layers",
    "resolve_model_adapter",
    "resolve_model_adapter_by_architecture",
    "resolve_model_adapter_by_type",
    "text_config_of",
    "unsupported_architecture_message",
]
