"""The model configuration gate and the CF-13 model profile.

`load_config` reads a model `config.json` and refuses any architecture
this converter does not serve. Both VLM (`Qwen3_5ForConditionalGeneration`
with `model_type: "qwen3_5"`) and text-only (`Qwen3_5ForCausalLM` with
`model_type: "qwen3_5_text"` or `"qwen3_5"`) checkpoints of this family
are accepted; anything outside the closed set is refused by name.

`build_profile` derives the profile from the real configuration and the
emitted index, never from a marketing name or a parameter count. It
records the configuration identity, the crate path, the layer split read
from `layer_types`, the quantization parameters, the alignment, the
shard mapping, the exclusion set, the CF-8 one-time load transforms with
their target counts checked against the real key set, the tensor
inventory counts, the runtime files, and optional speculator metadata.

Expected failures are `ConfigError` and `ProfileError`; malformed input
raises nothing else.
"""

from __future__ import annotations

import fnmatch
import json
from pathlib import Path

from .classify import Classification
from .reconcile import (
    BIASES_SUFFIX,
    PACKED_SUFFIX,
    SCALES_SUFFIX,
    UNDERSCORE_BIASES_SUFFIX,
    UNDERSCORE_PACKED_SUFFIX,
    UNDERSCORE_SCALES_SUFFIX,
    quantized_module_keys,
)

# Supported architectures of the Qwen3.5 / Qwen3.8 family.
ARCHITECTURE = "Qwen3_5ForConditionalGeneration"
TEXT_ONLY_ARCHITECTURE = "Qwen3_5ForCausalLM"

# Supported Inkling-2-Mini looped MoE architecture.
INKLING2_ARCHITECTURE = "Inkling2LoopForConditionalGeneration"
INKLING2_MODEL_TYPE = "inkling2_loop"
INKLING2_CRATE_PATH = "crates/models/inkling2"

SUPPORTED_ARCHITECTURES = (
    ARCHITECTURE,
    TEXT_ONLY_ARCHITECTURE,
    INKLING2_ARCHITECTURE,
)

MODEL_TYPE = "qwen3_5"
TEXT_MODEL_TYPE = "qwen3_5_text"

# The vision tower of this family declares its model type under two spellings.
VISION_MODEL_TYPES = ("qwen3_5_vision", "qwen3_5")

# CF-13. The profile records the crate path the loading spec owns.
CRATE_PATH = "crates/models/qwen3_5"

REQUIRED_TEXT_FIELDS = (
    "num_hidden_layers",
    "hidden_size",
    "intermediate_size",
    "vocab_size",
    "layer_types",
)

INKLING2_REQUIRED_TEXT_FIELDS = (
    "num_hidden_layers",
    "hidden_size",
    "intermediate_size",
    "vocab_size",
    "n_routed_experts",
    "num_experts_per_tok",
)


class ConfigError(Exception):
    """The model configuration names an unsupported architecture."""


class ProfileError(Exception):
    """A profile cannot be built from the configuration and index."""


def is_inkling2_config(config: dict) -> bool:
    """Return True when `config` describes an `inkling2_loop` checkpoint."""
    return (
        config.get("model_type") == INKLING2_MODEL_TYPE
        or config.get("architectures") == [INKLING2_ARCHITECTURE]
    )


def is_text_only_config(config: dict) -> bool:
    """Return True when `config` describes a text-only `Qwen3_5ForCausalLM`."""
    architectures = config.get("architectures")
    return (
        architectures == [TEXT_ONLY_ARCHITECTURE]
        and not isinstance(config.get("vision_config"), dict)
    )


def text_config_of(config: dict) -> dict:
    """Return the text configuration sub-object (or top-level for text-only)."""
    nested = config.get("text_config")
    if isinstance(nested, dict):
        return nested
    return config


def load_config(path: Path | str) -> dict:
    """Read and gate the model configuration.

    Every refusal names the field and the value it found, so an unknown
    architecture is reported as itself and never silently converted.
    """
    target = Path(path)
    try:
        document = json.loads(target.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"cannot read {target.name}: {exc}") from None
    except json.JSONDecodeError as exc:
        raise ConfigError(f"{target.name} is not valid JSON: {exc}") from None
    if not isinstance(document, dict):
        raise ConfigError(f"{target.name} is not a JSON object")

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
        return document

    if architectures == [TEXT_ONLY_ARCHITECTURE]:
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
            if not isinstance(vision, dict) or vision.get("model_type") not in VISION_MODEL_TYPES:
                raise ConfigError(
                    f"vision_config.model_type is "
                    f"{vision.get('model_type') if isinstance(vision, dict) else vision!r}; "
                    f"this converter serves only {VISION_MODEL_TYPES!r}"
                )
        for field in REQUIRED_TEXT_FIELDS:
            if field not in text:
                raise ConfigError(f"text_config.{field} is missing")
        return document

    if architectures == [INKLING2_ARCHITECTURE]:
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
        return document

    raise ConfigError(
        f"architectures is {architectures!r}; this converter serves only "
        f"{[ARCHITECTURE]!r}, {[TEXT_ONLY_ARCHITECTURE]!r}, or "
        f"{[INKLING2_ARCHITECTURE]!r}"
    )


def _linear_and_full_layers(text_config: dict) -> tuple[int, int]:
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


def _transform_targets(key: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatchcase(key, pattern) for pattern in patterns)


def _expected_transform_counts(
    text_config: dict, *, kept_mtp_layers: int = 0
) -> tuple[int, int]:
    """Derive the transform target counts from the layer classes."""
    linear, full = _linear_and_full_layers(text_config)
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
        for suffix, packed_suffix in (
            (SCALES_SUFFIX, PACKED_SUFFIX),
            (BIASES_SUFFIX, PACKED_SUFFIX),
            (UNDERSCORE_SCALES_SUFFIX, UNDERSCORE_PACKED_SUFFIX),
            (UNDERSCORE_BIASES_SUFFIX, UNDERSCORE_PACKED_SUFFIX),
        ):
            if name.endswith(suffix):
                modules.add(name[: -len(suffix)] + packed_suffix)
                break

    for module in sorted(modules):
        missing = sorted(set(quantized_module_keys(module)) - emitted)
        if missing:
            raise ProfileError(
                f"emitted index holds the companions of quantized module "
                f"'{module}' but not '{missing[0]}'"
            )

    module_emitted = {
        name for module in modules for name in quantized_module_keys(module)
    }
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

    if is_inkling2_config(config):
        return _build_inkling2_profile(
            config,
            metadata,
            weight_map,
            alignment=alignment,
            classification=classification,
            runtime_files=runtime_files,
            speculator=speculator,
            drafter=drafter,
        )

    text = text_config_of(config)
    vision = config.get("vision_config")
    linear_layers, full_layers = _linear_and_full_layers(text)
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

    profile_doc: dict = {
        "profile_version": 1,
        "architecture": config["architectures"][0],
        "model_type": config["model_type"],
        "crate_path": CRATE_PATH,
        "text_config": {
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
        },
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
        "one_time_transforms": transforms,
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

    if speculator is not None:
        profile_doc["speculator"] = speculator
    if drafter is not None:
        profile_doc["drafter"] = drafter
    if mtp is not None:
        profile_doc["mtp"] = mtp

    return profile_doc


def _build_inkling2_profile(
    config: dict,
    metadata: dict,
    weight_map: dict,
    *,
    alignment: int,
    classification: Classification,
    runtime_files: tuple[str, ...],
    speculator: dict | None,
    drafter: dict | None,
) -> dict:
    """Build the model profile for an `inkling2_loop` checkpoint."""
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

    profile_doc: dict = {
        "profile_version": 1,
        "architecture": config["architectures"][0],
        "model_type": config["model_type"],
        "crate_path": INKLING2_CRATE_PATH,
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
        "one_time_transforms": (),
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

    vision = config.get("vision_config")
    if isinstance(vision, dict):
        profile_doc["vision_config"] = dict(vision)
    if speculator is not None:
        profile_doc["speculator"] = speculator
    if drafter is not None:
        profile_doc["drafter"] = drafter
    return profile_doc
