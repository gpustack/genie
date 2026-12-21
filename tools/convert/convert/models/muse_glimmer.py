"""Muse Glimmer 1.5 (`muse_glimmer`) model adapter.

Exports `meta-models/Muse-Glimmer-1.5-30B` checkpoints into Genie's MLX-native
affine group-64 layout (`NormWeightCentering::OneCentered`):

- Pre-folds `+1.0` into the four zero-centered per-layer sandwich text RMSNorm
  weights (`input_layernorm`, `post_attention_layernorm`,
  `pre_feedforward_layernorm`, and `post_feedforward_layernorm`) when
  converting a raw HF checkpoint, matching Genie's `qwen4` and `clover`
  converter convention, while leaving final `model.language_model.norm.weight`
  (standard unshifted RMSNorm `w`) and ViT LayerNorm weights
  (`model.vision_tower.*`) untouched and never double-shifting an already
  one-centered checkpoint.
- Preserves the entire ViT-G/14 perception encoder (`model.vision_tower.*`),
  adapter (`model.vision_adapter.*`), projection (`model.vision_projection.weight`),
  and all text RMSNorms verbatim in full precision (`BF16`/`F32`).
- Keeps all dense FFN projections (`mlp.{gate_proj,up_proj,down_proj}.weight`)
  at `Q4G64` in `q4-dynamic` so Apple9+ ANE FFN co-prefill stays eligible across
  every layer.
- Supports `--method awq` and `--preserve-sensitive <gates|sensitive|trunk>`
  while refusing `non-expert` cleanly on dense `muse_glimmer`.
- Strips HF-only `{% generation %}` tags from `chat_template.jinja`.

Pure Python 3.11+ standard library only.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any

from ..quantize import bf16_u16_to_f32
from ..reader import SourceHeader, read_header, read_payload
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
from .qwen4 import (
    _DTYPE_ITEM_BYTES,
    RowSliceSegment,
    VirtualTensorSpec,
    strip_jinja_generation_tags,
)

MUSE_GLIMMER_ARCHITECTURE = "MuseGlimmerForConditionalGeneration"
MUSE_GLIMMER_MODEL_TYPE = "muse_glimmer"
MUSE_GLIMMER_TEXT_MODEL_TYPE = "muse_glimmer_text"
MUSE_GLIMMER_VISION_MODEL_TYPE = "muse_glimmer_vision"
MUSE_GLIMMER_CRATE_PATH = "crates/models/muse_glimmer"
MUSE_GLIMMER_SOURCE_REPO = "meta-models/Muse-Glimmer-1.5-30B"
MUSE_GLIMMER_DEFAULT_LICENSE = "apache-2.0"

MUSE_GLIMMER_MANIFEST_PATH = CONVERT_ROOT / "manifest_muse_glimmer.toml"
MUSE_GLIMMER_QUANTIZED_CLASSES = (
    "attention_projection",
    "mlp_projection",
    "embedding_and_head",
)

MUSE_GLIMMER_REQUIRED_TEXT_FIELDS = (
    "num_hidden_layers",
    "hidden_size",
    "intermediate_size",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "vocab_size",
    "sliding_window",
    "layer_types",
)

MUSE_GLIMMER_REQUIRED_VISION_FIELDS = (
    "num_hidden_layers",
    "hidden_size",
    "intermediate_size",
    "num_attention_heads",
    "patch_size",
)

MUSE_GLIMMER_REQUIRED_RUNTIME_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "processor_config.json",
)
MUSE_GLIMMER_OPTIONAL_RUNTIME_FILES = (
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
)

MUSE_GLIMMER_LAYER_NORM_NAMES = (
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "pre_feedforward_layernorm.weight",
    "post_feedforward_layernorm.weight",
)
MUSE_GLIMMER_ZERO_CENTERED_NORM_SUFFIXES = tuple(
    f".{name}" for name in MUSE_GLIMMER_LAYER_NORM_NAMES
)
MUSE_GLIMMER_VISION_PREFIXES = (
    "model.vision_tower.",
    "model.vision_adapter.",
    "model.vision_projection.",
)

# `<|eom|>` (200007) closes internal recipient messages and must never be EOS.
MUSE_GLIMMER_EOM_TOKEN_ID = 200007

_FULL_PRECISION_DTYPES = frozenset({"BF16", "F32"})


class MuseGlimmerConvertError(Exception):
    """A Muse Glimmer checkpoint violates expected tensor layout or config invariants."""


def is_muse_glimmer_config(config: dict) -> bool:
    """Return True when `config` describes a `muse_glimmer` checkpoint."""
    return (
        config.get("model_type") == MUSE_GLIMMER_MODEL_TYPE
        or config.get("architectures") == [MUSE_GLIMMER_ARCHITECTURE]
    )


def runtime_files_for_config(config: dict) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return `(required, optional)` runtime files for a Muse Glimmer config."""
    del config
    return MUSE_GLIMMER_REQUIRED_RUNTIME_FILES, MUSE_GLIMMER_OPTIONAL_RUNTIME_FILES


def _require_pos_int(doc: dict, prefix: str, field: str) -> int:
    val = doc.get(field)
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ConfigError(f"{prefix}{field} must be a positive integer, got {val!r}")
    return val


def _require_pos_float(doc: dict, prefix: str, field: str) -> float:
    val = doc.get(field)
    if (
        isinstance(val, bool)
        or not isinstance(val, (int, float))
        or not math.isfinite(float(val))
        or float(val) <= 0.0
    ):
        raise ConfigError(f"{prefix}{field} must be a positive finite number, got {val!r}")
    return float(val)


def _attention_layer_counts(text: dict) -> tuple[int, int]:
    """Validate `text_config.layer_types` and return `(sliding_count, full_count)`."""
    layer_types = text.get("layer_types")
    if not isinstance(layer_types, list) or not layer_types:
        raise ConfigError("text_config.layer_types must be a non-empty list")
    sliding = sum(1 for kind in layer_types if kind == "sliding_attention")
    full = sum(1 for kind in layer_types if kind == "full_attention")
    other = len(layer_types) - sliding - full
    if other:
        raise ConfigError(
            f"text_config.layer_types holds {other} entries that are neither "
            "'sliding_attention' nor 'full_attention'"
        )
    num_layers = text.get("num_hidden_layers")
    if sliding + full != num_layers:
        raise ConfigError(
            f"text_config.layer_types holds {sliding + full} entries against "
            f"num_hidden_layers={num_layers}"
        )
    return sliding, full


def validate_muse_glimmer_config(document: dict) -> None:
    """Validate a `muse_glimmer` `config.json` document."""
    architectures = document.get("architectures")
    if architectures is not None and architectures != [MUSE_GLIMMER_ARCHITECTURE]:
        raise ConfigError(
            f"architectures is {architectures!r}; expected [{MUSE_GLIMMER_ARCHITECTURE!r}]"
        )
    if document.get("model_type") != MUSE_GLIMMER_MODEL_TYPE:
        raise ConfigError(
            f"model_type is {document.get('model_type')!r}; expected "
            f"{MUSE_GLIMMER_MODEL_TYPE!r}"
        )

    text = document.get("text_config")
    if not isinstance(text, dict):
        raise ConfigError("text_config is missing")
    if text.get("model_type") != MUSE_GLIMMER_TEXT_MODEL_TYPE:
        raise ConfigError(
            f"text_config.model_type is {text.get('model_type')!r}; expected "
            f"{MUSE_GLIMMER_TEXT_MODEL_TYPE!r}"
        )

    for field in MUSE_GLIMMER_REQUIRED_TEXT_FIELDS:
        if field not in text:
            raise ConfigError(f"text_config.{field} is missing")

    num_layers = _require_pos_int(text, "text_config.", "num_hidden_layers")
    _require_pos_int(text, "text_config.", "hidden_size")
    _require_pos_int(text, "text_config.", "intermediate_size")
    num_q_heads = _require_pos_int(text, "text_config.", "num_attention_heads")
    num_kv_heads = _require_pos_int(text, "text_config.", "num_key_value_heads")
    if num_q_heads % num_kv_heads != 0:
        raise ConfigError(
            f"text_config.num_attention_heads ({num_q_heads}) must be divisible by "
            f"num_key_value_heads ({num_kv_heads})"
        )
    _require_pos_int(text, "text_config.", "head_dim")
    _require_pos_int(text, "text_config.", "vocab_size")
    _require_pos_int(text, "text_config.", "sliding_window")
    _attention_layer_counts(text)

    if text.get("tie_word_embeddings", False) is not False:
        raise ConfigError("muse_glimmer requires text_config.tie_word_embeddings = false")

    rope_thetas = text.get("layer_rope_theta")
    if rope_thetas is not None:
        if not isinstance(rope_thetas, list) or len(rope_thetas) != num_layers:
            raise ConfigError(
                f"text_config.layer_rope_theta must be a list of length {num_layers}"
            )
        layer_types = text["layer_types"]
        for idx, (kind, theta) in enumerate(zip(layer_types, rope_thetas)):
            if (
                isinstance(theta, bool)
                or not isinstance(theta, (int, float))
                or not math.isfinite(float(theta))
                or float(theta) < 0.0
            ):
                raise ConfigError(
                    f"text_config.layer_rope_theta[{idx}] must be a non-negative finite number, got {theta!r}"
                )
            if kind == "full_attention" and float(theta) != 0.0:
                raise ConfigError(
                    f"text_config.layer_rope_theta[{idx}] must be 0 for full_attention (NoPE), got {theta!r}"
                )
            if kind == "sliding_attention" and float(theta) <= 0.0:
                raise ConfigError(
                    f"text_config.layer_rope_theta[{idx}] must be > 0 for sliding_attention, got {theta!r}"
                )

    for opt_pos in (
        "final_logit_softcapping",
        "output_multiplier",
        "qk_scale_factor",
        "rms_norm_eps",
        "post_norm_eps",
    ):
        if opt_pos in text:
            _require_pos_float(text, "text_config.", opt_pos)

    vision = document.get("vision_config")
    if vision is not None:
        if not isinstance(vision, dict):
            raise ConfigError("vision_config must be a JSON object")
        if vision.get("model_type") != MUSE_GLIMMER_VISION_MODEL_TYPE:
            raise ConfigError(
                f"vision_config.model_type is {vision.get('model_type')!r}; expected "
                f"{MUSE_GLIMMER_VISION_MODEL_TYPE!r}"
            )
        for field in MUSE_GLIMMER_REQUIRED_VISION_FIELDS:
            if field not in vision:
                raise ConfigError(f"vision_config.{field} is missing")
        v_layers = _require_pos_int(vision, "vision_config.", "num_hidden_layers")
        _require_pos_int(vision, "vision_config.", "hidden_size")
        _require_pos_int(vision, "vision_config.", "intermediate_size")
        _require_pos_int(vision, "vision_config.", "num_attention_heads")
        _require_pos_int(vision, "vision_config.", "patch_size")
        v_types = vision.get("layer_types")
        if v_types is not None:
            if not isinstance(v_types, list) or len(v_types) != v_layers:
                raise ConfigError(
                    f"vision_config.layer_types must be a list of length {v_layers}"
                )
            bad = [
                kind for kind in v_types if kind not in ("window_attention", "full_attention")
            ]
            if bad:
                raise ConfigError(
                    f"vision_config.layer_types contains unsupported entry {bad[0]!r}"
                )


def _gates_rules(bits: int | None) -> list[PrecisionRule]:
    """Rules for embeddings and attention output gate projections."""
    return [
        PrecisionRule("model.language_model.embed_tokens.weight", bits),
        PrecisionRule("model.language_model.layers.*.self_attn.gate_proj.weight", bits),
    ]


def _boundary_rules(bits: int | None) -> list[PrecisionRule]:
    """Rules for untied embeddings and lm_head."""
    return [
        PrecisionRule("model.language_model.embed_tokens.weight", bits),
        PrecisionRule("lm_head.weight", bits),
    ]


def _attention_rules(bits: int | None) -> list[PrecisionRule]:
    """Rules for all self-attention projections (Q/K/V/O and gate_proj)."""
    return [
        PrecisionRule("model.language_model.layers.*.self_attn.*_proj.weight", bits),
    ]


def build_dynamic_preset_rules(
    preset: str, num_hidden_layers: int | None = None
) -> tuple[int, tuple[PrecisionRule, ...]]:
    """Return `(base_bits, rules)` for a Muse Glimmer dynamic precision preset.

    FFN projections (`mlp.{gate_proj,up_proj,down_proj}.weight`) remain at the
    base bit width across all 52 layers so `q4-dynamic` keeps every layer at
    `Q4G64` and eligible for Apple9+ ANE FFN co-prefill.
    """
    del num_hidden_layers
    if preset == "q4-dynamic":
        return 4, tuple([*_boundary_rules(8), *_attention_rules(6)])
    if preset == "q5-dynamic":
        return 5, tuple([*_boundary_rules(8), *_attention_rules(8)])
    if preset == "q6-dynamic":
        return 6, tuple([*_boundary_rules(8), *_attention_rules(8)])
    # `q8-dynamic`: all attention & MLP at Q8G64; untied embed/lm_head in BF16.
    return 8, tuple(_boundary_rules(None))


def build_preserve_sensitive_rules(tier: str) -> tuple[PrecisionRule, ...]:
    """Return BF16 (`bits=None`) rules for a dense Muse Glimmer `--preserve-sensitive` tier."""
    if tier == "gates":
        return tuple(_gates_rules(None))
    if tier == "sensitive":
        return tuple(
            [
                *_boundary_rules(None),
                PrecisionRule(
                    "model.language_model.layers.*.self_attn.gate_proj.weight", None
                ),
            ]
        )
    if tier == "trunk":
        return tuple([*_boundary_rules(None), *_attention_rules(None)])
    if tier == "non-expert":
        raise ValueError(
            "--preserve-sensitive non-expert is refused on dense model 'muse_glimmer' "
            "because it has no routed experts and would emit zero quantized projections; "
            "use one of: gates, sensitive, trunk"
        )
    raise ValueError(
        f"unknown --preserve-sensitive tier '{tier}'; "
        f"expected one of {', '.join(PRESERVE_SENSITIVE_TIERS)}"
    )


def is_muse_glimmer_zero_centered_norm(key: str) -> bool:
    """Return True when `key` is a zero-centered (`1 + w`) layer RMSNorm weight.

    Upstream `meta-models/Muse-Glimmer-1.5-30B` uses zero-centered `(1 + w)`
    weights on the four per-layer sandwich norms (`input_layernorm`,
    `post_attention_layernorm`, `pre_feedforward_layernorm`,
    `post_feedforward_layernorm`), whereas final
    `model.language_model.norm.weight` uses standard unshifted RMSNorm `w`.
    """
    if key.startswith(MUSE_GLIMMER_VISION_PREFIXES):
        return False
    return key.endswith(MUSE_GLIMMER_ZERO_CENTERED_NORM_SUFFIXES)


def source_uses_zero_centered_norms(
    weight_map: dict[str, str],
    headers: dict[str, SourceHeader],
    config: dict,
) -> bool:
    """Detect whether the source Muse Glimmer checkpoint stores zero-centered norms.

    Raw HF `meta-models/Muse-Glimmer-1.5-30B` stores zero-centered RMSNorm
    weights (`(1 + w) * rms_norm(x)`) and carries no `quantization` block.
    Pre-sanitized Genie MLX checkpoints carry a `quantization` block (or
    `norm_weight_centering == "one_centered"`) and must never be shifted twice.
    """
    del weight_map, headers
    if config.get("norm_weight_centering") == "one_centered":
        return False
    return not isinstance(config.get("quantization"), dict)


def discover_muse_glimmer_virtual_sources(
    source_dir: Path,
    weight_map: dict[str, str],
    headers: dict[str, SourceHeader],
    config: dict,
) -> dict[str, VirtualTensorSpec]:
    """Build `VirtualTensorSpec` records covering every tensor in a Muse Glimmer source.

    Only the four zero-centered per-layer sandwich text RMSNorm kinds receive
    `fold_norm_plus_one=True` when converting from a raw HF source; final
    `model.language_model.norm.weight`, vision tower LayerNorms, and all linear
    projections copy or quantize verbatim.
    """
    fold_norms = source_uses_zero_centered_norms(weight_map, headers, config)
    specs: dict[str, VirtualTensorSpec] = {}
    for key, shard_name in sorted(weight_map.items()):
        header = headers[shard_name]
        entry = header.entry(key)
        should_fold = fold_norms and is_muse_glimmer_zero_centered_norm(key)

        if len(entry.shape) >= 2 and entry.dtype in _DTYPE_ITEM_BYTES:
            leading_rows = 1
            for dim in entry.shape[:-1]:
                leading_rows *= dim
            row_bytes = entry.shape[-1] * _DTYPE_ITEM_BYTES[entry.dtype]
            seg = RowSliceSegment(
                shard_name=shard_name,
                shard_path=source_dir / shard_name,
                header=header,
                entry=entry,
                byte_offset=0,
                row_count=leading_rows,
                row_bytes=row_bytes,
            )
        else:
            seg = RowSliceSegment(
                shard_name=shard_name,
                shard_path=source_dir / shard_name,
                header=header,
                entry=entry,
                byte_offset=0,
                row_count=1,
                row_bytes=entry.nbytes,
            )
        specs[key] = VirtualTensorSpec(
            name=key,
            dtype=entry.dtype,
            shape=entry.shape,
            nbytes=entry.nbytes,
            host_shard=shard_name,
            segments=(seg,),
            fold_norm_plus_one=should_fold,
        )
    return specs


def discover_sources(
    source: Path,
    weight_map: dict[str, str],
    headers: dict[str, SourceHeader],
    config: dict,
    *,
    error_cls: type[Exception] = ValueError,
) -> DiscoveredSources:
    """Discover virtual sources for Muse Glimmer norm sanitization."""
    del error_cls
    return DiscoveredSources(
        virtual_tensors=discover_muse_glimmer_virtual_sources(
            source, weight_map, headers, config
        )
    )


def postprocess_muse_glimmer_runtime_files(
    source: Path, out: Path, copied: tuple[str, ...]
) -> tuple[str, ...]:
    """Strip HF-only `{% generation %}` tags from `chat_template.jinja`."""
    del source
    jinja_path = out / "chat_template.jinja"
    if jinja_path.is_file():
        raw = jinja_path.read_text(encoding="utf-8")
        cleaned = strip_jinja_generation_tags(raw)
        if cleaned != raw and cleaned.strip():
            jinja_path.write_text(cleaned, encoding="utf-8")
    return copied


def _decode_float_tensor(payload: bytes | bytearray, dtype: str, key: str) -> list[float]:
    if dtype == "BF16":
        if len(payload) % 2 != 0:
            raise MuseGlimmerConvertError(f"'{key}': odd BF16 byte count {len(payload)}")
        u16s = struct.unpack(f"<{len(payload) // 2}H", payload)
        return [bf16_u16_to_f32(u) for u in u16s]
    if dtype == "F32":
        if len(payload) % 4 != 0:
            raise MuseGlimmerConvertError(f"'{key}': unaligned F32 byte count {len(payload)}")
        return list(struct.unpack(f"<{len(payload) // 4}f", payload))
    raise MuseGlimmerConvertError(f"'{key}': unsupported norm dtype '{dtype}'")


def _check_preserved_vision_and_norms(
    cfg: dict,
    all_tensors: dict[str, tuple[str, str, int, tuple[int, ...]]],
) -> tuple[list[tuple[str, str, str]], list[str]]:
    """Verify vision tensors and text RMSNorms stay unquantized in BF16/F32."""
    findings: list[tuple[str, str, str]] = []
    norm_keys: list[str] = []

    text = cfg.get("text_config")
    if not isinstance(text, dict):
        return findings, norm_keys
    raw_layers = text.get("num_hidden_layers")
    if isinstance(raw_layers, bool) or not isinstance(raw_layers, int) or raw_layers <= 0:
        findings.append(
            ("config.json", "text_config.num_hidden_layers", "missing or invalid")
        )
        return findings, norm_keys
    num_layers = int(raw_layers)

    # Every vision tensor must stay verbatim in BF16/F32 with zero quantized companions.
    for name, (shard_name, dtype, _, _) in sorted(all_tensors.items()):
        if not name.startswith(MUSE_GLIMMER_VISION_PREFIXES):
            continue
        if name.endswith((".scales", ".biases", "_scales", "_biases")):
            findings.append(
                (
                    shard_name,
                    name,
                    "vision tensor must not carry quantized scales/biases",
                )
            )
        elif dtype not in _FULL_PRECISION_DTYPES:
            findings.append(
                (
                    shard_name,
                    name,
                    f"vision tensor has dtype '{dtype}', expected BF16 or F32",
                )
            )

    required_norms = ["model.language_model.norm.weight"]
    for idx in range(num_layers):
        prefix = f"model.language_model.layers.{idx}."
        for norm_name in MUSE_GLIMMER_LAYER_NORM_NAMES:
            required_norms.append(f"{prefix}{norm_name}")

    for key in required_norms:
        info = all_tensors.get(key)
        if info is None:
            findings.append(
                (
                    "model.safetensors.index.json",
                    key,
                    f"missing required text RMSNorm tensor '{key}'",
                )
            )
            continue
        shard_name, dtype, _, _ = info
        if dtype not in _FULL_PRECISION_DTYPES:
            findings.append(
                (
                    shard_name,
                    key,
                    f"text RMSNorm tensor has dtype '{dtype}', expected BF16 or F32",
                )
            )
            continue
        norm_keys.append(key)

    return findings, norm_keys


def _check_text_norm_means(
    out: Path,
    all_tensors: dict[str, tuple[str, str, int, tuple[int, ...]]],
    norm_keys: list[str],
) -> list[tuple[str, str, str]]:
    """Verify sanitized Muse Glimmer text RMSNorms are finite and one-centered."""
    findings: list[tuple[str, str, str]] = []
    headers_cache: dict[str, SourceHeader] = {}
    means: list[float] = []

    for key in norm_keys:
        info = all_tensors.get(key)
        if info is None:
            continue
        shard_name, dtype, _, _ = info
        shard_path = out / shard_name
        if not shard_path.is_file():
            continue
        hdr = headers_cache.get(shard_name)
        if hdr is None:
            try:
                hdr = read_header(shard_path)
            except Exception as exc:  # noqa: BLE001
                findings.append((shard_name, key, f"cannot read shard header: {exc}"))
                continue
            headers_cache[shard_name] = hdr
        try:
            payload = read_payload(shard_path, hdr, hdr.entry(key))
            vals = _decode_float_tensor(payload, dtype, key)
        except Exception as exc:  # noqa: BLE001
            findings.append((shard_name, key, f"cannot decode RMSNorm payload: {exc}"))
            continue
        if not vals:
            findings.append((shard_name, key, "RMSNorm tensor is empty"))
            continue
        if not all(math.isfinite(v) for v in vals):
            findings.append((shard_name, key, f"RMSNorm '{key}' contains non-finite values"))
            continue
        if is_muse_glimmer_zero_centered_norm(key):
            means.append(sum(vals) / len(vals))

    if means:
        avg = sum(means) / len(means)
        # On upstream Muse Glimmer 1.5, raw zero-centered mean is ~ -0.13 and
        # pre-folded one-centered mean is ~ +0.87 (post_attention ~ +0.52).
        if avg < 0.25:
            findings.append(
                (
                    "model.safetensors.index.json",
                    "RMSNorm",
                    f"Muse Glimmer text RMSNorm aggregate mean {avg:.3f} < 0.25; "
                    "weights appear unsanitized zero-centered instead of one-centered",
                )
            )
        elif avg > 1.75 and sum(1 for m in means if m > 1.65) * 3 >= len(means) * 2:
            findings.append(
                (
                    "model.safetensors.index.json",
                    "RMSNorm",
                    f"Muse Glimmer text RMSNorm aggregate mean {avg:.3f} > 1.75; "
                    "weights appear double-shifted (+1.0)",
                )
            )
    return findings


def _check_runtime_integrity(out: Path) -> list[tuple[str, str, str]]:
    """Verify JSON integrity of `generation_config.json` and EOS exclusions."""
    findings: list[tuple[str, str, str]] = []
    gen_path = out / "generation_config.json"
    if gen_path.is_file():
        try:
            gen_cfg = json.loads(gen_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            findings.append(("generation_config.json", "", f"unreadable JSON: {exc}"))
        else:
            if not isinstance(gen_cfg, dict):
                findings.append(
                    ("generation_config.json", "", "generation_config.json is not a JSON object")
                )
            else:
                eos = gen_cfg.get("eos_token_id")
                eos_ids = (
                    eos
                    if isinstance(eos, list)
                    else ([eos] if isinstance(eos, int) and not isinstance(eos, bool) else [])
                )
                if MUSE_GLIMMER_EOM_TOKEN_ID in eos_ids:
                    findings.append(
                        (
                            "generation_config.json",
                            "eos_token_id",
                            f"<|eom|> token {MUSE_GLIMMER_EOM_TOKEN_ID} must not be listed in eos_token_id",
                        )
                    )
    return findings


def validate_muse_glimmer_output(
    out: Path,
    cfg: dict,
    all_tensors: dict[str, tuple[str, str, int, tuple[int, ...]]],
) -> list[tuple[str, str, str]]:
    """Validate Muse Glimmer config, vision/norm preservation, norm centering, and EOS."""
    findings: list[tuple[str, str, str]] = []
    try:
        validate_muse_glimmer_config(cfg)
    except ConfigError as exc:
        findings.append(("config.json", "", str(exc)))

    tensor_findings, norm_keys = _check_preserved_vision_and_norms(cfg, all_tensors)
    findings.extend(tensor_findings)
    findings.extend(_check_text_norm_means(out, all_tensors, norm_keys))
    findings.extend(_check_runtime_integrity(out))
    return findings


def build_muse_glimmer_profile(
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
    """Build the model profile for a `muse_glimmer` checkpoint."""
    del mtp
    text = text_config_of(config)
    sliding_layers, full_layers = _attention_layer_counts(text)

    text_summary: dict = {
        "model_type": text.get("model_type", MUSE_GLIMMER_TEXT_MODEL_TYPE),
        "num_hidden_layers": text["num_hidden_layers"],
        "sliding_attention_layers": sliding_layers,
        "full_attention_layers": full_layers,
        "hidden_size": text["hidden_size"],
        "intermediate_size": text["intermediate_size"],
        "num_attention_heads": text["num_attention_heads"],
        "num_key_value_heads": text["num_key_value_heads"],
        "head_dim": text["head_dim"],
        "sliding_window": text["sliding_window"],
        "vocab_size": text["vocab_size"],
        "tie_word_embeddings": text.get("tie_word_embeddings", False),
    }
    for key in (
        "max_position_embeddings",
        "qk_scale_factor",
        "output_multiplier",
        "final_logit_softcapping",
        "rms_norm_eps",
        "post_norm_eps",
    ):
        if key in text:
            text_summary[key] = text[key]

    profile_doc = base_profile_doc(
        config,
        metadata,
        weight_map,
        crate_path=MUSE_GLIMMER_CRATE_PATH,
        text_summary=text_summary,
        alignment=alignment,
        classification=classification,
        runtime_files=runtime_files,
        speculator=speculator,
        drafter=drafter,
        preserve_sensitive=preserve_sensitive,
    )
    profile_doc["norm_weight_centering"] = "one_centered"

    vision = config.get("vision_config")
    if isinstance(vision, dict):
        profile_doc["vision_config"] = {
            key: vision[key]
            for key in (
                "model_type",
                "num_hidden_layers",
                "hidden_size",
                "intermediate_size",
                "num_attention_heads",
                "patch_size",
                "patch_temporal",
                "merge_size",
                "video_compression_ratio",
            )
            if key in vision
        }
    return profile_doc


ADAPTER = ModelAdapter(
    name="muse_glimmer",
    model_type=MUSE_GLIMMER_MODEL_TYPE,
    model_types=(MUSE_GLIMMER_MODEL_TYPE,),
    architectures=(MUSE_GLIMMER_ARCHITECTURE,),
    crate_path=MUSE_GLIMMER_CRATE_PATH,
    manifest_path=MUSE_GLIMMER_MANIFEST_PATH,
    quantized_classes=MUSE_GLIMMER_QUANTIZED_CLASSES,
    allows_manifest_exclude=False,
    build_dynamic_preset_rules=build_dynamic_preset_rules,
    build_preserve_sensitive_rules=build_preserve_sensitive_rules,
    validate_config=validate_muse_glimmer_config,
    build_profile=build_muse_glimmer_profile,
    runtime_files_for_config=runtime_files_for_config,
    postprocess_runtime_files=postprocess_muse_glimmer_runtime_files,
    supports_hadamard=False,
    supports_awq=True,
    supports_mtp=False,
    mtp_unsupported_reason=f"unsupported architecture ({MUSE_GLIMMER_MODEL_TYPE})",
    discover_sources=discover_sources,
    card_preserved_items=("vision adapter/projection", "4 layer RMSNorms"),
    include_mlx_framework_tag=True,
    validate_output=validate_muse_glimmer_output,
    default_source_repo=MUSE_GLIMMER_SOURCE_REPO,
    default_license=MUSE_GLIMMER_DEFAULT_LICENSE,
)
