"""The model configuration gate and the CF-13 model profile.

`load_config` reads a model `config.json`, resolves its owning adapter under
`convert.models`, and delegates architecture-specific config validation.
Anything outside the registered architecture set is refused by name.

`build_profile` validates the emitted index structure, recovers the
classification when absent, and delegates architecture-specific profile
construction to the resolved model adapter.

Expected failures are `ConfigError` and `ProfileError`; malformed input
raises nothing else.
"""

from __future__ import annotations

import json
from pathlib import Path

from .classify import Classification
from .models import (
    SUPPORTED_ARCHITECTURES,
    ConfigError,
    ProfileError,
    resolve_model_adapter,
    resolve_model_adapter_by_architecture,
    text_config_of,
)
from .models.clover import (
    CLOVER_ARCHITECTURE,
    CLOVER_CRATE_PATH,
    CLOVER_MODEL_TYPE,
    CLOVER_REQUIRED_TEXT_FIELDS,
    is_clover_config,
)
from .models.inkling2 import (
    INKLING2_ARCHITECTURE,
    INKLING2_CRATE_PATH,
    INKLING2_MODEL_TYPE,
    INKLING2_REQUIRED_TEXT_FIELDS,
    is_inkling2_config,
)
from .models.minicpm5 import (
    MINICPM5_ARCHITECTURE,
    MINICPM5_CRATE_PATH,
    MINICPM5_MODEL_TYPE,
    MINICPM5_REQUIRED_TEXT_FIELDS,
    is_minicpm5_config,
)
from .models.mistral_large5 import (
    MISTRAL_LARGE5_ARCHITECTURE,
    MISTRAL_LARGE5_CRATE_PATH,
    MISTRAL_LARGE5_MODEL_TYPE,
    MISTRAL_LARGE5_REQUIRED_TEXT_FIELDS,
    is_mistral_large5_config,
    is_mistral_large5_params,
    synthesize_config_from_params,
)
from .models.qwen3_5 import (
    ARCHITECTURE,
    CONV_TRANSPOSE_TARGETS,
    CRATE_PATH,
    MODEL_TYPE,
    MTP_EXTRA_NORM_OFFSET_TARGETS,
    NORM_OFFSET_TARGETS,
    REQUIRED_TEXT_FIELDS,
    TEXT_MODEL_TYPE,
    TEXT_ONLY_ARCHITECTURE,
    TEXT_ONLY_CONV_TRANSPOSE_TARGETS,
    TEXT_ONLY_NORM_OFFSET_TARGETS,
    VISION_MODEL_TYPES,
    is_qwen3_5_config,
    is_text_only_config,
)
from .models.qwen4 import (
    QWEN4_ARCHITECTURE,
    QWEN4_CRATE_PATH,
    QWEN4_MODEL_TYPE,
    QWEN4_REQUIRED_TEXT_FIELDS,
    QWEN4_TEXT_MODEL_TYPE,
    QWEN4_TEXT_ONLY_ARCHITECTURE,
    QWEN4_VISION_MODEL_TYPES,
    is_qwen4_config,
)
from .reconcile import (
    BIASES_SUFFIX,
    PACKED_SUFFIX,
    SCALES_SUFFIX,
    UNDERSCORE_BIASES_SUFFIX,
    UNDERSCORE_PACKED_SUFFIX,
    UNDERSCORE_SCALES_SUFFIX,
    quantized_module_keys,
)


def load_config(path: Path | str) -> dict:
    """Read and gate the model configuration (`config.json` or Megatron `params.json`).

    Every refusal names the field and the value it found, so an unknown
    architecture is reported as itself and never silently converted.
    """
    target = Path(path)
    if not target.is_file() and target.name == "config.json":
        params_fallback = target.parent / "params.json"
        if params_fallback.is_file():
            target = params_fallback
    try:
        document = json.loads(target.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"cannot read {target.name}: {exc}") from None
    except json.JSONDecodeError as exc:
        raise ConfigError(f"{target.name} is not valid JSON: {exc}") from None
    if not isinstance(document, dict):
        raise ConfigError(f"{target.name} is not a JSON object")

    if is_mistral_large5_params(document):
        document = synthesize_config_from_params(document)

    adapter = resolve_model_adapter_by_architecture(document.get("architectures"))
    adapter.validate_config(document)
    return document


def _metadata_of(index: dict) -> dict:
    metadata = index.get("metadata") if isinstance(index, dict) else None
    if not isinstance(metadata, dict):
        raise ProfileError("the index has no metadata object")
    return metadata


def _weight_map_of(index: dict) -> dict:
    weight_map = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(weight_map, dict) or not weight_map:
        raise ProfileError("the index has no non-empty weight_map object")
    for name, output in weight_map.items():
        if not isinstance(name, str) or not name:
            raise ProfileError("the weight_map holds a key that is not a string")
        if not isinstance(output, str) or not output:
            raise ProfileError(f"emitted key '{name}' names no output file")
    return weight_map


def _check_padding_stays_out(index: dict, weight_map: dict) -> None:
    padding_map = index.get("padding_map", {})
    if not isinstance(padding_map, dict):
        raise ProfileError("the index padding_map is not an object")
    for output, keys in padding_map.items():
        if not isinstance(keys, list):
            raise ProfileError(f"padding for '{output}' is not a list of keys")
        for key in keys:
            if key in weight_map:
                raise ProfileError(
                    f"padding key '{key}' of '{output}' also appears in the "
                    "weight_map, so an inventory count would include padding"
                )


def classification_from_index(index: dict) -> Classification:
    """Recover the three classes from the emitted index alone."""
    metadata = _metadata_of(index)
    weight_map = _weight_map_of(index)
    _check_padding_stays_out(index, weight_map)

    excluded = metadata.get("excluded_keys", [])
    if not isinstance(excluded, list) or not all(
        isinstance(key, str) and key for key in excluded
    ):
        raise ProfileError("the index declares no usable excluded key list")
    if len(set(excluded)) != len(excluded):
        raise ProfileError("the index declares an excluded key twice")
    for key in excluded:
        if key in weight_map:
            raise ProfileError(
                f"excluded key '{key}' also appears in the weight_map"
            )

    emitted = set(weight_map)
    modules: set[str] = set()
    for name in sorted(emitted):
        if name.endswith(".router_biases"):
            continue
        for suffix, packed_suffix in (
            (SCALES_SUFFIX, PACKED_SUFFIX),
            (BIASES_SUFFIX, PACKED_SUFFIX),
            (UNDERSCORE_SCALES_SUFFIX, UNDERSCORE_PACKED_SUFFIX),
            (UNDERSCORE_BIASES_SUFFIX, UNDERSCORE_PACKED_SUFFIX),
        ):
            if name.endswith(suffix):
                modules.add(name[: -len(suffix)] + packed_suffix)
                break

    quant_meta = metadata.get("quantization") if isinstance(metadata.get("quantization"), dict) else {}
    default_mode = quant_meta.get("mode", "affine")
    raw_overrides = quant_meta.get("overrides") if isinstance(quant_meta.get("overrides"), dict) else {}

    def _module_mode(mod_key: str) -> str:
        for suf in (PACKED_SUFFIX, UNDERSCORE_PACKED_SUFFIX):
            if mod_key.endswith(suf):
                base = mod_key[: -len(suf)]
                ov = raw_overrides.get(base)
                if isinstance(ov, dict) and isinstance(ov.get("mode"), str):
                    return ov["mode"]
                break
        return str(default_mode)

    module_emitted: set[str] = set()
    for module in sorted(modules):
        w_key, s_key, b_key = quantized_module_keys(module)
        if _module_mode(module) == "mxfp4":
            expected_keys = (w_key, s_key)
        else:
            expected_keys = (w_key, s_key, b_key)
        missing = sorted(set(expected_keys) - emitted)
        if missing:
            raise ProfileError(
                f"emitted index holds the companions of quantized module "
                f"'{module}' but not '{missing[0]}'"
            )
        module_emitted.update(expected_keys)

    return Classification(
        excluded=tuple(sorted(excluded)),
        quantized=tuple(sorted(modules)),
        preserved=tuple(sorted(emitted - module_emitted)),
    )


def build_profile(
    config: dict,
    index: dict,
    *,
    classification: Classification | None = None,
    runtime_files: tuple[str, ...] = (),
    speculator: dict | None = None,
    drafter: dict | None = None,
    mtp: dict | None = None,
    preserve_sensitive: str | None = None,
    method: str | None = None,
    source_repo: str | None = None,
) -> dict:
    """Build the CF-13 profile from the configuration and the index."""
    metadata = _metadata_of(index)
    weight_map = _weight_map_of(index)
    _check_padding_stays_out(index, weight_map)

    alignment = metadata.get("alignment")
    if isinstance(alignment, bool) or not isinstance(alignment, int) or alignment <= 0:
        raise ProfileError(
            f"the index records no usable alignment; found {alignment!r}"
        )

    if classification is None:
        classification = classification_from_index(index)

    adapter = resolve_model_adapter(config)
    profile = adapter.build_profile(
        config,
        metadata,
        weight_map,
        alignment=alignment,
        classification=classification,
        runtime_files=runtime_files,
        speculator=speculator,
        drafter=drafter,
        mtp=mtp,
        preserve_sensitive=preserve_sensitive,
    )
    if method is not None:
        profile["method"] = method
    if source_repo is not None:
        profile["source_repo"] = source_repo
    return profile


__all__ = [
    "ARCHITECTURE",
    "CLOVER_ARCHITECTURE",
    "CLOVER_CRATE_PATH",
    "CLOVER_MODEL_TYPE",
    "CLOVER_REQUIRED_TEXT_FIELDS",
    "CONV_TRANSPOSE_TARGETS",
    "CRATE_PATH",
    "ConfigError",
    "INKLING2_ARCHITECTURE",
    "INKLING2_CRATE_PATH",
    "INKLING2_MODEL_TYPE",
    "INKLING2_REQUIRED_TEXT_FIELDS",
    "MINICPM5_ARCHITECTURE",
    "MINICPM5_CRATE_PATH",
    "MINICPM5_MODEL_TYPE",
    "MINICPM5_REQUIRED_TEXT_FIELDS",
    "MODEL_TYPE",
    "MTP_EXTRA_NORM_OFFSET_TARGETS",
    "NORM_OFFSET_TARGETS",
    "ProfileError",
    "QWEN4_ARCHITECTURE",
    "QWEN4_CRATE_PATH",
    "QWEN4_MODEL_TYPE",
    "QWEN4_REQUIRED_TEXT_FIELDS",
    "QWEN4_TEXT_MODEL_TYPE",
    "QWEN4_TEXT_ONLY_ARCHITECTURE",
    "QWEN4_VISION_MODEL_TYPES",
    "REQUIRED_TEXT_FIELDS",
    "SUPPORTED_ARCHITECTURES",
    "TEXT_MODEL_TYPE",
    "TEXT_ONLY_ARCHITECTURE",
    "TEXT_ONLY_CONV_TRANSPOSE_TARGETS",
    "TEXT_ONLY_NORM_OFFSET_TARGETS",
    "VISION_MODEL_TYPES",
    "build_profile",
    "classification_from_index",
    "is_clover_config",
    "is_inkling2_config",
    "is_minicpm5_config",
    "is_qwen3_5_config",
    "is_qwen4_config",
    "is_text_only_config",
    "load_config",
    "text_config_of",
]
