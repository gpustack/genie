"""Cohere Transcribe 2.0 (`cohere_asr_v2`) model adapter.

Supports both `CohereLabs/cohere-transcribe-2.0-nano` (24L encoder hidden 768,
4L decoder hidden 1024) and `CohereLabs/cohere-transcribe-2.0` (48L encoder
hidden 1280, 8L decoder hidden 1024) through one shared adapter:

- Squeezes 3D FastConformer `encoder.layers.<L>.conv.pointwise_conv{1,2}.weight`
  from `[out, in, 1]` to 2D `[out, in]` via `VirtualTensorSpec` so affine
  group-64 quantization handles them without colliding with MoE 3D semantics.
- Preserves 1D additive `pointwise_conv{1,2}.bias` verbatim in BF16 alongside
  quantized 2D `.biases`.
- Preserves acoustic frontends (`preprocessor.featurizer.*`,
  `encoder.pre_encode.*`), `depthwise_conv.*`, `batch_norm.*` (including 0D
  `I64` `num_batches_tracked`), all `*norm*` weights, `aux_ctc.*` alignment
  heads, tied `token_embedding.weight`, and `encoder_bridge.weight` in BF16.
- Packages nested `alignment_tokenizer/{tokenizer,tokenizer_config}.json`
  alongside standard runtime assets and validates shape/bias/runtime invariants.

Pure Python 3.11+ standard library only.
"""

from __future__ import annotations

import json
import math
import re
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
)
from .qwen4 import _DTYPE_ITEM_BYTES, RowSliceSegment, VirtualTensorSpec

COHERE_ASR_V2_ARCHITECTURE = "CohereAsrV2ForConditionalGeneration"
COHERE_ASR_V2_MODEL_TYPE = "cohere_asr_v2"
COHERE_ASR_V2_CRATE_PATH = "crates/models/cohere_asr_v2"
COHERE_ASR_V2_DEFAULT_LICENSE = "apache-2.0"

COHERE_ASR_V2_MANIFEST_PATH = CONVERT_ROOT / "manifest_cohere_asr_v2.toml"
COHERE_ASR_V2_QUANTIZED_CLASSES = (
    "encoder_attention_projection",
    "encoder_ffn_projection",
    "encoder_conv_projection",
    "decoder_attention_projection",
    "decoder_ffn_projection",
)

COHERE_ASR_V2_REQUIRED_ENCODER_FIELDS = (
    "num_hidden_layers",
    "hidden_size",
    "num_attention_heads",
    "intermediate_size",
    "num_mel_bins",
)
COHERE_ASR_V2_REQUIRED_DECODER_FIELDS = (
    "num_hidden_layers",
    "hidden_size",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "intermediate_size",
    "vocab_size",
    "encoder_hidden_size",
)

COHERE_ASR_V2_REQUIRED_RUNTIME_FILES = (
    "config.json",
    "generation_config.json",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "alignment_tokenizer/tokenizer.json",
    "alignment_tokenizer/tokenizer_config.json",
)
COHERE_ASR_V2_OPTIONAL_RUNTIME_FILES: tuple[str, ...] = ()

_POINTWISE_CONV_WEIGHT_RE = re.compile(
    r"^encoder\.layers\.(\d+)\.conv\.pointwise_conv([12])\.weight$"
)
_ALWAYS_PRESERVED_NORM_RE = re.compile(r"(?:^|\.)[^.]*norm[^.]*\.(?:weight|bias)$")
_ALWAYS_PRESERVED_BIAS_RE = re.compile(
    r"^encoder\.layers\.\d+\.(?:"
    r"conv\.pointwise_conv[12]\.bias"
    r"|feed_forward[12]\.[^.]+\.bias"
    r"|self_attn\.linear_out\.bias"
    r")$"
)

_ALWAYS_PRESERVED_PREFIXES = (
    "preprocessor.featurizer.",
    "encoder.pre_encode.",
    "aux_ctc.",
)
_ALWAYS_PRESERVED_EXACT = (
    "encoder.final_norm.weight",
    "transf_decoder._decoder.embedding.token_embedding.weight",
    "transf_decoder._decoder.encoder_bridge.weight",
    "transf_decoder._decoder.final_norm.weight",
)


def is_cohere_asr_v2_config(config: dict) -> bool:
    """Return True when `config` describes a `cohere_asr_v2` checkpoint."""
    return (
        config.get("model_type") == COHERE_ASR_V2_MODEL_TYPE
        or config.get("architectures") == [COHERE_ASR_V2_ARCHITECTURE]
    )


def runtime_files_for_config(config: dict) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return `(required, optional)` runtime files for a Cohere ASR v2 config."""
    del config
    return COHERE_ASR_V2_REQUIRED_RUNTIME_FILES, COHERE_ASR_V2_OPTIONAL_RUNTIME_FILES


def _require_pos_int(section: dict, section_name: str, field: str) -> int:
    if field not in section:
        raise ConfigError(f"{section_name}.{field} is missing")
    val = section[field]
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ConfigError(
            f"{section_name}.{field} must be a positive integer, got {val!r}"
        )
    return val


def validate_cohere_asr_v2_config(document: dict) -> None:
    """Validate a `cohere_asr_v2` `config.json` document."""
    architectures = document.get("architectures")
    if architectures is not None and architectures != [COHERE_ASR_V2_ARCHITECTURE]:
        raise ConfigError(
            f"architectures is {architectures!r}; expected [{COHERE_ASR_V2_ARCHITECTURE!r}]"
        )
    if document.get("model_type") != COHERE_ASR_V2_MODEL_TYPE:
        raise ConfigError(
            f"model_type is {document.get('model_type')!r}; expected "
            f"{COHERE_ASR_V2_MODEL_TYPE!r}"
        )

    enc = document.get("encoder_config")
    if not isinstance(enc, dict):
        raise ConfigError("encoder_config is missing")
    enc_vals = {
        field: _require_pos_int(enc, "encoder_config", field)
        for field in COHERE_ASR_V2_REQUIRED_ENCODER_FIELDS
    }
    if enc_vals["hidden_size"] % enc_vals["num_attention_heads"] != 0:
        raise ConfigError(
            f"encoder_config.hidden_size ({enc_vals['hidden_size']}) must be "
            f"divisible by num_attention_heads ({enc_vals['num_attention_heads']})"
        )

    dec = document.get("decoder_config")
    if not isinstance(dec, dict):
        raise ConfigError("decoder_config is missing")
    dec_vals = {
        field: _require_pos_int(dec, "decoder_config", field)
        for field in COHERE_ASR_V2_REQUIRED_DECODER_FIELDS
    }
    if dec_vals["num_attention_heads"] % dec_vals["num_key_value_heads"] != 0:
        raise ConfigError(
            f"decoder_config.num_attention_heads ({dec_vals['num_attention_heads']}) "
            "must be divisible by num_key_value_heads "
            f"({dec_vals['num_key_value_heads']})"
        )
    if dec_vals["encoder_hidden_size"] != enc_vals["hidden_size"]:
        raise ConfigError(
            f"decoder_config.encoder_hidden_size ({dec_vals['encoder_hidden_size']}) "
            f"disagrees with encoder_config.hidden_size ({enc_vals['hidden_size']})"
        )

    align = document.get("alignment_head_config")
    if align is not None:
        if not isinstance(align, dict):
            raise ConfigError("alignment_head_config must be an object when present")
        for layer_key in ("word_timestamp_layer", "word_boundary_layer"):
            if layer_key in align:
                layer_idx = align[layer_key]
                if (
                    isinstance(layer_idx, bool)
                    or not isinstance(layer_idx, int)
                    or not (0 <= layer_idx < enc_vals["num_hidden_layers"])
                ):
                    raise ConfigError(
                        f"alignment_head_config.{layer_key} ({layer_idx!r}) is out of "
                        f"range for {enc_vals['num_hidden_layers']} encoder layers"
                    )


def _pointwise_conv_rules(bits: int | None) -> list[PrecisionRule]:
    """Rules for FastConformer GLU pointwise convolution projections."""
    return [
        PrecisionRule("encoder.layers.*.conv.pointwise_conv1.weight", bits),
        PrecisionRule("encoder.layers.*.conv.pointwise_conv2.weight", bits),
    ]


def _encoder_attention_rules(bits: int | None) -> list[PrecisionRule]:
    """Rules for FastConformer bidirectional self-attention projections."""
    return [
        PrecisionRule("encoder.layers.*.self_attn.linear_q.weight", bits),
        PrecisionRule("encoder.layers.*.self_attn.linear_k.weight", bits),
        PrecisionRule("encoder.layers.*.self_attn.linear_v.weight", bits),
        PrecisionRule("encoder.layers.*.self_attn.linear_out.weight", bits),
    ]


def _decoder_rules(bits: int | None) -> list[PrecisionRule]:
    """Rules for all decoder self-attention, cross-attention, and SwiGLU projections."""
    return [
        PrecisionRule(
            "transf_decoder._decoder.layers.*.self_attention.*_proj.weight", bits
        ),
        PrecisionRule(
            "transf_decoder._decoder.layers.*.cross_attention.*_proj.weight", bits
        ),
        PrecisionRule("transf_decoder._decoder.layers.*.ffn.*_proj.weight", bits),
    ]


_COHERE_ASR_V2_NANO_TOTAL_LAYERS = 28
_COHERE_ASR_V2_NANO_ENCODER_LAYERS = 24
_DEFAULT_WORD_TIMESTAMP_LAYER = 8
_COMPACT_ENCODER_MAX_HIDDEN_SIZE = 1024
_FINAL_ENCODER_LAYER_INDICES = (23, 47)


def _encoder_ffn_layer_rules(
    layer_indices: tuple[int, ...] | range, bits: int | None
) -> list[PrecisionRule]:
    """Rules for FastConformer Macaron FFN projections on specific encoder layers."""
    return [
        PrecisionRule(f"encoder.layers.{idx}.feed_forward*.*_proj.weight", bits)
        for idx in layer_indices
    ]


def _extract_encoder_geometry(
    config: dict[str, Any] | None,
) -> tuple[int | None, int | None, int | None]:
    """Extract `(encoder_hidden_size, encoder_num_layers, word_timestamp_layer)` from `config`."""
    if not isinstance(config, dict):
        return None, None, None
    enc = config.get("encoder_config")
    enc_hidden: int | None = None
    enc_layers: int | None = None
    if isinstance(enc, dict):
        raw_h = enc.get("hidden_size")
        if isinstance(raw_h, int) and not isinstance(raw_h, bool) and raw_h > 0:
            enc_hidden = raw_h
        raw_l = enc.get("num_hidden_layers")
        if isinstance(raw_l, int) and not isinstance(raw_l, bool) and raw_l > 0:
            enc_layers = raw_l

    word_ts_layer: int | None = None
    for section_key in ("alignment_head_config", "aux_ctc"):
        section = config.get(section_key)
        if isinstance(section, dict) and "word_timestamp_layer" in section:
            raw_ts = section["word_timestamp_layer"]
            if (
                isinstance(raw_ts, int)
                and not isinstance(raw_ts, bool)
                and raw_ts >= 0
            ):
                word_ts_layer = raw_ts
                break
    return enc_hidden, enc_layers, word_ts_layer


def build_dynamic_preset_rules(
    preset: str,
    num_hidden_layers: int | None = None,
    *,
    config: dict[str, Any] | None = None,
    encoder_hidden_size: int | None = None,
    encoder_num_layers: int | None = None,
    word_timestamp_layer: int | None = None,
) -> tuple[int, tuple[PrecisionRule, ...]]:
    """Return `(base_bits, rules)` for a `cohere_asr_v2` dynamic precision preset."""
    if preset == "q4-dynamic":
        # Encoder FFNs at Q4G64; encoder attn & pointwise convs at Q6G64;
        # compact decoder trunk at Q8G64 to guard transcript/silence stability.
        rules: list[PrecisionRule] = [
            *_encoder_attention_rules(6),
            *_pointwise_conv_rules(6),
            *_decoder_rules(8),
        ]
        cfg_hidden, cfg_layers, cfg_ts_layer = _extract_encoder_geometry(config)
        eff_hidden = (
            encoder_hidden_size if encoder_hidden_size is not None else cfg_hidden
        )
        eff_enc_layers = (
            encoder_num_layers if encoder_num_layers is not None else cfg_layers
        )
        eff_ts_layer = (
            word_timestamp_layer
            if word_timestamp_layer is not None
            else (
                cfg_ts_layer
                if cfg_ts_layer is not None
                else _DEFAULT_WORD_TIMESTAMP_LAYER
            )
        )
        # Compact encoders (D <= 1024, e.g. Nano 24L+4L=28 or synthetic D=64)
        # need 5-bit CTC-stem Macaron FFNs (layers 0..=word_timestamp_layer) to
        # preserve CJK 10 ms frame peaks and a 6-bit final encoder FFN to
        # prevent zero-Mel silence loops.
        is_compact_encoder = (
            eff_hidden <= _COMPACT_ENCODER_MAX_HIDDEN_SIZE
            if eff_hidden is not None
            else num_hidden_layers == _COHERE_ASR_V2_NANO_TOTAL_LAYERS
        )
        if is_compact_encoder:
            if eff_enc_layers is not None and eff_enc_layers > 0:
                last_enc_layer = eff_enc_layers - 1
            elif num_hidden_layers == _COHERE_ASR_V2_NANO_TOTAL_LAYERS:
                last_enc_layer = _COHERE_ASR_V2_NANO_ENCODER_LAYERS - 1
            elif num_hidden_layers is not None and num_hidden_layers > 0:
                last_enc_layer = num_hidden_layers - 1
            else:
                last_enc_layer = _COHERE_ASR_V2_NANO_ENCODER_LAYERS - 1
            ctc_stem_end = min(eff_ts_layer, last_enc_layer)
            rules.extend(_encoder_ffn_layer_rules(range(0, ctc_stem_end + 1), 5))
            rules.extend(_encoder_ffn_layer_rules((last_enc_layer,), 6))
        return 4, tuple(rules)
    if preset == "q5-dynamic":
        # Encoder FFNs at Q5G64; encoder attn, pointwise convs & decoder at Q8G64.
        return 5, tuple(
            [
                *_encoder_attention_rules(8),
                *_pointwise_conv_rules(8),
                *_decoder_rules(8),
            ]
        )
    if preset == "q6-dynamic":
        # Encoder FFNs at Q6G64; encoder attn, pointwise convs & decoder at Q8G64.
        return 6, tuple(
            [
                *_encoder_attention_rules(8),
                *_pointwise_conv_rules(8),
                *_decoder_rules(8),
            ]
        )
    # `q8-dynamic`: all quantized encoder & decoder projections at Q8G64;
    # acoustic frontends, norms, aux_ctc, token_embedding & encoder_bridge stay BF16.
    return 8, ()


def build_preserve_sensitive_rules(
    tier: str,
    *,
    config: dict[str, Any] | None = None,
    word_timestamp_layer: int | None = None,
    last_encoder_layers: tuple[int, ...] | None = None,
) -> tuple[PrecisionRule, ...]:
    """Return high-precision/BF16 rules for a `cohere_asr_v2` `--preserve-sensitive` tier."""
    if tier == "gates":
        return tuple(_pointwise_conv_rules(None))
    _, cfg_layers, cfg_ts_layer = _extract_encoder_geometry(config)
    eff_ts_layer = (
        word_timestamp_layer
        if word_timestamp_layer is not None
        else (
            cfg_ts_layer
            if cfg_ts_layer is not None
            else _DEFAULT_WORD_TIMESTAMP_LAYER
        )
    )
    if cfg_layers is not None and cfg_layers > 0:
        ctc_stem_end = min(eff_ts_layer, cfg_layers - 1)
        eff_last_layers = (
            last_encoder_layers
            if last_encoder_layers is not None
            else (cfg_layers - 1,)
        )
    else:
        ctc_stem_end = eff_ts_layer
        eff_last_layers = (
            last_encoder_layers
            if last_encoder_layers is not None
            else _FINAL_ENCODER_LAYER_INDICES
        )

    if tier == "sensitive":
        return tuple(
            [
                *_pointwise_conv_rules(None),
                *_decoder_rules(None),
                *_encoder_ffn_layer_rules(range(0, ctc_stem_end + 1), 6),
                *_encoder_ffn_layer_rules(eff_last_layers, 6),
            ]
        )
    if tier == "trunk":
        return tuple(
            [
                *_pointwise_conv_rules(None),
                *_decoder_rules(None),
                *_encoder_attention_rules(None),
                *_encoder_ffn_layer_rules(range(0, ctc_stem_end + 1), 8),
                *_encoder_ffn_layer_rules(eff_last_layers, 8),
            ]
        )
    if tier == "non-expert":
        raise ValueError(
            "--preserve-sensitive non-expert is refused on dense model 'cohere_asr_v2' "
            "because it has no routed experts and would emit zero quantized projections; "
            "use one of: gates, sensitive, trunk"
        )
    raise ValueError(
        f"unknown --preserve-sensitive tier '{tier}'; "
        f"expected one of {', '.join(PRESERVE_SENSITIVE_TIERS)}"
    )


def is_pointwise_conv_weight(key: str) -> bool:
    """Return True when `key` is an encoder `conv.pointwise_conv{1,2}.weight` tensor."""
    return _POINTWISE_CONV_WEIGHT_RE.match(key) is not None


def _is_always_preserved(name: str) -> bool:
    if name in _ALWAYS_PRESERVED_EXACT:
        return True
    if name.startswith(_ALWAYS_PRESERVED_PREFIXES):
        return True
    if ".conv.depthwise_conv." in name or ".conv.batch_norm." in name:
        return True
    if _ALWAYS_PRESERVED_NORM_RE.search(name) is not None:
        return True
    if _ALWAYS_PRESERVED_BIAS_RE.match(name) is not None:
        return True
    return False


def _segment_for_entry(
    source_dir: Path,
    shard_name: str,
    header: SourceHeader,
    entry: HeaderEntry,
    shape: tuple[int, ...],
) -> RowSliceSegment:
    if len(shape) >= 2 and entry.dtype in _DTYPE_ITEM_BYTES:
        leading_rows = math.prod(shape[:-1])
        row_bytes = shape[-1] * _DTYPE_ITEM_BYTES[entry.dtype]
    else:
        leading_rows = 1
        row_bytes = entry.nbytes
    return RowSliceSegment(
        shard_name=shard_name,
        shard_path=source_dir / shard_name,
        header=header,
        entry=entry,
        byte_offset=0,
        row_count=leading_rows,
        row_bytes=row_bytes,
    )


def discover_cohere_asr_v2_virtual_sources(
    source_dir: Path,
    weight_map: dict[str, str],
    headers: dict[str, SourceHeader],
    config: dict,
    *,
    error_cls: type[Exception] = ValueError,
) -> dict[str, VirtualTensorSpec]:
    """Build `VirtualTensorSpec` records squeezing 3D `[out, in, 1]` pointwise convs to 2D."""
    del config
    specs: dict[str, VirtualTensorSpec] = {}
    for key, shard_name in sorted(weight_map.items()):
        header = headers[shard_name]
        entry = header.entry(key)
        out_shape = entry.shape
        if is_pointwise_conv_weight(key):
            if len(entry.shape) == 3 and entry.shape[2] == 1:
                out_shape = (entry.shape[0], entry.shape[1])
            elif len(entry.shape) != 2:
                raise error_cls(
                    f"'{key}': expected 3D [out, in, 1] or 2D [out, in] pointwise "
                    f"conv weight, got shape {list(entry.shape)}"
                )
        specs[key] = VirtualTensorSpec(
            name=key,
            dtype=entry.dtype,
            shape=out_shape,
            nbytes=entry.nbytes,
            host_shard=shard_name,
            segments=(
                _segment_for_entry(source_dir, shard_name, header, entry, out_shape),
            ),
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
    """Discover virtual sources for `cohere_asr_v2` checkpoints."""
    return DiscoveredSources(
        virtual_tensors=discover_cohere_asr_v2_virtual_sources(
            source, weight_map, headers, config, error_cls=error_cls
        )
    )


def check_emitted_tensors(all_tensors: dict) -> list[tuple[str, str, str]]:
    """Reject un-squeezed 3D pointwise convs or quantized acoustic/sensitive tensors."""
    from ..reconcile import BIASES_SUFFIX, SCALES_SUFFIX

    findings: list[tuple[str, str, str]] = []
    for name, (shard_name, dtype, _, shape) in sorted(all_tensors.items()):
        if is_pointwise_conv_weight(name) and len(shape) != 2:
            findings.append(
                (
                    shard_name,
                    name,
                    f"pointwise_conv weight has shape {list(shape)}; expected "
                    "squeezed 2D [out, in] (or packed 2D U32) tensor",
                )
            )
        if _is_always_preserved(name):
            if name.endswith(".num_batches_tracked"):
                if dtype != "I64":
                    findings.append(
                        (
                            shard_name,
                            name,
                            f"preserved counter '{name}' has dtype '{dtype}', expected 'I64'",
                        )
                    )
            elif dtype not in ("BF16", "F32"):
                findings.append(
                    (
                        shard_name,
                        name,
                        f"preserved tensor '{name}' has dtype '{dtype}', expected BF16 or F32",
                    )
                )
            base = name[: -len(".weight")] if name.endswith(".weight") else name
            for suffix in (SCALES_SUFFIX, BIASES_SUFFIX):
                companion = f"{base}{suffix}"
                if companion in all_tensors:
                    findings.append(
                        (
                            shard_name,
                            name,
                            f"preserved tensor '{name}' has unexpected quantized "
                            f"companion '{companion}'",
                        )
                    )
    return findings


def validate_cohere_asr_v2_output(
    out: Path,
    cfg: dict,
    all_tensors: dict[str, tuple[str, str, int, tuple[int, ...]]],
) -> list[tuple[str, str, str]]:
    """Validate `cohere_asr_v2` config, squeezed pointwise convs, `.bias`/`.biases`, and alignment tokenizer."""
    findings: list[tuple[str, str, str]] = []
    try:
        validate_cohere_asr_v2_config(cfg)
    except ConfigError as exc:
        return [("config.json", "", str(exc))]

    enc = cfg["encoder_config"]
    enc_layers = int(enc["num_hidden_layers"])
    enc_hidden = int(enc["hidden_size"])
    has_conv_bias = bool(enc.get("convolution_bias", True))

    for layer_idx in range(enc_layers):
        for conv_idx, expected_out in ((1, enc_hidden * 2), (2, enc_hidden)):
            base = f"encoder.layers.{layer_idx}.conv.pointwise_conv{conv_idx}"
            w_key = f"{base}.weight"
            b_key = f"{base}.bias"
            s_key = f"{base}.scales"
            qb_key = f"{base}.biases"

            w_info = all_tensors.get(w_key)
            if w_info is None:
                findings.append(
                    ("config.json", w_key, f"missing expected tensor '{w_key}'")
                )
                continue
            w_shard, w_dtype, _, w_shape = w_info
            if len(w_shape) != 2:
                findings.append(
                    (
                        w_shard,
                        w_key,
                        f"pointwise_conv weight has shape {list(w_shape)}; "
                        "expected 2D [out, in]",
                    )
                )
            elif w_shape[0] != expected_out:
                findings.append(
                    (
                        w_shard,
                        w_key,
                        f"pointwise_conv weight has out_features {w_shape[0]}, "
                        f"expected {expected_out}",
                    )
                )

            if w_dtype == "U32":
                s_info = all_tensors.get(s_key)
                qb_info = all_tensors.get(qb_key)
                if s_info is None or len(s_info[3]) != 2:
                    findings.append(
                        (
                            w_shard,
                            s_key,
                            f"quantized pointwise_conv '{w_key}' is missing 2D '{s_key}'",
                        )
                    )
                if qb_info is None or len(qb_info[3]) != 2:
                    findings.append(
                        (
                            w_shard,
                            qb_key,
                            f"quantized pointwise_conv '{w_key}' is missing 2D '{qb_key}'",
                        )
                    )

            if has_conv_bias:
                b_info = all_tensors.get(b_key)
                if b_info is None:
                    findings.append(
                        (
                            w_shard,
                            b_key,
                            f"missing 1D additive bias '{b_key}' alongside '{w_key}'",
                        )
                    )
                else:
                    b_shard, b_dtype, _, b_shape = b_info
                    if b_dtype not in ("BF16", "F32") or b_shape != (expected_out,):
                        findings.append(
                            (
                                b_shard,
                                b_key,
                                f"additive bias has dtype '{b_dtype}' shape {list(b_shape)}, "
                                f"expected BF16 or F32 [{expected_out}]",
                            )
                        )

    for rel in ("alignment_tokenizer/tokenizer.json", "alignment_tokenizer/tokenizer_config.json"):
        path = out / rel
        if not path.is_file():
            continue
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            findings.append((rel, "", f"{rel} is unreadable: {exc}"))
            continue
        if not isinstance(doc, dict):
            findings.append((rel, "", f"{rel} is not a JSON object"))

    return findings


def build_cohere_asr_v2_profile(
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
    """Build the model profile for a `cohere_asr_v2` checkpoint."""
    del mtp
    enc = config["encoder_config"]
    dec = config["decoder_config"]
    enc_layers = int(enc["num_hidden_layers"])
    dec_layers = int(dec["num_hidden_layers"])
    text_summary: dict = {
        "model_type": config["model_type"],
        "is_encoder_decoder": True,
        "num_hidden_layers": enc_layers + dec_layers,
        "encoder_num_hidden_layers": enc_layers,
        "encoder_hidden_size": enc["hidden_size"],
        "encoder_intermediate_size": enc["intermediate_size"],
        "encoder_num_attention_heads": enc["num_attention_heads"],
        "decoder_num_hidden_layers": dec_layers,
        "decoder_hidden_size": dec["hidden_size"],
        "decoder_intermediate_size": dec["intermediate_size"],
        "decoder_num_attention_heads": dec["num_attention_heads"],
        "decoder_num_key_value_heads": dec["num_key_value_heads"],
        "head_dim": dec["head_dim"],
        "vocab_size": dec["vocab_size"],
        "tie_word_embeddings": config.get("tie_word_embeddings", True),
    }
    profile_doc = base_profile_doc(
        config,
        metadata,
        weight_map,
        crate_path=COHERE_ASR_V2_CRATE_PATH,
        text_summary=text_summary,
        alignment=alignment,
        classification=classification,
        runtime_files=runtime_files,
        speculator=speculator,
        drafter=drafter,
        preserve_sensitive=preserve_sensitive,
    )
    align_cfg = config.get("alignment_head_config")
    if isinstance(align_cfg, dict):
        profile_doc["alignment_head_config"] = dict(align_cfg)
    return profile_doc


ADAPTER = ModelAdapter(
    name="cohere_asr_v2",
    model_type=COHERE_ASR_V2_MODEL_TYPE,
    model_types=(COHERE_ASR_V2_MODEL_TYPE,),
    architectures=(COHERE_ASR_V2_ARCHITECTURE,),
    crate_path=COHERE_ASR_V2_CRATE_PATH,
    manifest_path=COHERE_ASR_V2_MANIFEST_PATH,
    quantized_classes=COHERE_ASR_V2_QUANTIZED_CLASSES,
    allows_manifest_exclude=False,
    build_dynamic_preset_rules=build_dynamic_preset_rules,
    build_preserve_sensitive_rules=build_preserve_sensitive_rules,
    validate_config=validate_cohere_asr_v2_config,
    build_profile=build_cohere_asr_v2_profile,
    runtime_files_for_config=runtime_files_for_config,
    supports_hadamard=False,
    supports_awq=False,
    supports_mtp=False,
    mtp_unsupported_reason=f"unsupported architecture ({COHERE_ASR_V2_MODEL_TYPE})",
    discover_sources=discover_sources,
    check_emitted_tensors=check_emitted_tensors,
    card_preserved_items=(
        "`preprocessor.featurizer.*`",
        "`encoder.pre_encode.*`",
        "`depthwise_conv`",
        "`batch_norm`",
        "`aux_ctc.*`",
        "`token_embedding`",
        "`encoder_bridge`",
    ),
    include_mlx_framework_tag=False,
    validate_output=validate_cohere_asr_v2_output,
    default_license=COHERE_ASR_V2_DEFAULT_LICENSE,
)
