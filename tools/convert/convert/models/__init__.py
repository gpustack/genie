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
    from .qwen4 import VirtualTensorSpec

CONVERT_ROOT = Path(__file__).resolve().parent.parent.parent
PRESERVE_SENSITIVE_TIERS = ("gates", "sensitive", "trunk", "non-expert")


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
class DiscoveredSources:
    """Optional architecture-synthesized source tensors discovered before planning."""

    stacked_experts: dict[str, StackedExpertSpec] = field(default_factory=dict)
    unstacked_raw_keys: frozenset[str] = frozenset()
    virtual_tensors: dict[str, VirtualTensorSpec] = field(default_factory=dict)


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


from . import clover, inkling2, minicpm5, qwen3_5, qwen4  # noqa: E402

QWEN3_5 = qwen3_5.ADAPTER
INKLING2 = inkling2.ADAPTER
MINICPM5 = minicpm5.ADAPTER
QWEN4 = qwen4.ADAPTER
CLOVER = clover.ADAPTER

MODEL_ADAPTERS: tuple[ModelAdapter, ...] = (
    QWEN3_5,
    INKLING2,
    MINICPM5,
    QWEN4,
    CLOVER,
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
    "CONVERT_ROOT",
    "ConfigError",
    "DiscoveredSources",
    "INKLING2",
    "MINICPM5",
    "MODEL_ADAPTERS",
    "ModelAdapter",
    "PRESERVE_SENSITIVE_TIERS",
    "PrecisionRule",
    "ProfileError",
    "QUANTIZED_CLASSES_BY_MODEL_TYPE",
    "QWEN3_5",
    "QWEN4",
    "SUPPORTED_ARCHITECTURES",
    "base_profile_doc",
    "linear_and_full_layers",
    "resolve_model_adapter",
    "resolve_model_adapter_by_architecture",
    "resolve_model_adapter_by_type",
    "text_config_of",
    "unsupported_architecture_message",
]
