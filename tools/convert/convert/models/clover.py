"""Clover MoE (`clover_moe` / `CloverMoeModelLM`) model adapter and MLX sanitization.

Exports `Diffuspace/Clover-35B-A3B-Preview` checkpoints into Genie's MLX-compatible
affine group-64 layout (`NormWeightCentering::OneCentered`):

- Splits fused `mlp.experts.gate_up_proj` (`[E, 2*I, H]`) halves (`[0..I]` gate,
  `[I..2*I]` up) and renames `mlp.experts.down_proj` (`[E, H, I]`) into
  `mlp.switch_mlp.{gate_proj,up_proj,down_proj}.weight` streamingly.
- Pre-folds `+1.0` into zero-centered Clover RMSNorm weights (`input_layernorm`,
  `post_attention_layernorm`, `q_norm`, `k_norm`, `model.norm`) when converting a
  raw HF checkpoint, while NEVER double-shifting one-centered `linear_attn.norm.weight`
  or re-folding an already-sanitized MLX checkpoint.
- Transposes `linear_attn.conv1d.weight` from `[C, 1, K]` to MLX `[C, K, 1]`, while
  keeping `linear_attn.conv_right_weight` in its exact `[C, 1, K - 1]` layout.
- Preserves all `BD-GDN` parameters (`conv_right_weight`, `bd_softmax_logit_scale`,
  `bd_softmax_history_bias`, `bd_softmax_history_c`), GDN gates/conv/scalars
  (`conv1d.weight`, `A_log`, `dt_bias`, `in_proj_a`, `in_proj_b`), MoE routers
  (`mlp.gate.weight`), shared-expert gates (`mlp.shared_expert_gate.weight`), and
  RMSNorm weights in full precision (`BF16`/`F32`).

Pure Python 3.11+ standard library only.
"""

from __future__ import annotations

import importlib
import json
import math
import re
import struct
from pathlib import Path
from typing import Any

from ..quantize import bf16_u16_to_f32
from ..reader import HeaderEntry, SourceHeader, read_header, read_payload
from . import (
    CONVERT_ROOT,
    PRESERVE_SENSITIVE_TIERS,
    ConfigError,
    DiscoveredSources,
    ModelAdapter,
    PrecisionRule,
    base_profile_doc,
    linear_and_full_layers,
    text_config_of,
)
from .qwen4 import (
    _DTYPE_ITEM_BYTES,
    RowSliceSegment,
    VirtualTensorSpec,
    _parse_unstacked_expert_key,
    should_transpose_conv1d,
    strip_jinja_generation_tags,
)

CLOVER_ARCHITECTURE = "CloverMoeModelLM"
CLOVER_MODEL_TYPE = "clover_moe"
CLOVER_CRATE_PATH = "crates/models/clover"
CLOVER_SOURCE_REPO = "Diffuspace/Clover-35B-A3B-Preview"
CLOVER_DEFAULT_LICENSE = "apache-2.0"

CLOVER_MANIFEST_PATH = CONVERT_ROOT / "manifest_clover.toml"
CLOVER_QUANTIZED_CLASSES = (
    "moe_expert_projection",
    "linear_attention_projection",
    "full_attention_projection",
    "shared_expert_projection",
    "embedding_and_head",
)

CLOVER_REQUIRED_TEXT_FIELDS = (
    "num_hidden_layers",
    "hidden_size",
    "moe_intermediate_size",
    "vocab_size",
    "layer_types",
    "num_experts",
    "num_experts_per_tok",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
)

CLOVER_REQUIRED_RUNTIME_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
)
CLOVER_OPTIONAL_RUNTIME_FILES = (
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
)

# Zero-centered (`1 + w`) RMSNorm suffixes in raw Clover HF checkpoints.
# `linear_attn.norm.weight` is strictly excluded (always one-centered).
CLOVER_ZERO_CENTERED_NORM_SUFFIXES = (
    ".input_layernorm.weight",
    ".post_attention_layernorm.weight",
    ".self_attn.q_norm.weight",
    ".self_attn.k_norm.weight",
)

_GENERATION_TAG_PRESENT_RE = re.compile(r"\{%-?\s*(?:end)?generation\b")
_FULL_PRECISION_DTYPES = frozenset({"BF16", "F32"})


class CloverConvertError(Exception):
    """A Clover checkpoint violates expected tensor layout or config invariants."""


def is_clover_config(config: dict) -> bool:
    """Return True when `config` describes a `clover_moe` checkpoint."""
    return (
        config.get("model_type") == CLOVER_MODEL_TYPE
        or config.get("architectures") == [CLOVER_ARCHITECTURE]
    )


def runtime_files_for_config(config: dict) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return `(required, optional)` runtime files for a Clover config."""
    del config
    return CLOVER_REQUIRED_RUNTIME_FILES, CLOVER_OPTIONAL_RUNTIME_FILES


def _require_pos_int(doc: dict, field: str) -> int:
    val = doc.get(field)
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ConfigError(f"text_config.{field} must be a positive integer, got {val!r}")
    return val


def validate_clover_config(document: dict) -> None:
    """Validate a `clover_moe` `config.json` document."""
    architectures = document.get("architectures")
    if architectures is not None and architectures != [CLOVER_ARCHITECTURE]:
        raise ConfigError(
            f"architectures is {architectures!r}; expected [{CLOVER_ARCHITECTURE!r}]"
        )
    if document.get("model_type") != CLOVER_MODEL_TYPE:
        raise ConfigError(
            f"model_type is {document.get('model_type')!r}; expected {CLOVER_MODEL_TYPE!r}"
        )
    text = text_config_of(document)
    for field in CLOVER_REQUIRED_TEXT_FIELDS:
        if field not in text:
            raise ConfigError(f"text_config.{field} is missing")

    _require_pos_int(text, "num_hidden_layers")
    _require_pos_int(text, "hidden_size")
    _require_pos_int(text, "moe_intermediate_size")
    _require_pos_int(text, "vocab_size")
    num_experts = _require_pos_int(text, "num_experts")
    num_per_tok = _require_pos_int(text, "num_experts_per_tok")
    if num_per_tok > num_experts:
        raise ConfigError(
            f"num_experts_per_tok ({num_per_tok}) exceeds num_experts ({num_experts})"
        )
    num_attn_heads = _require_pos_int(text, "num_attention_heads")
    num_kv_heads = _require_pos_int(text, "num_key_value_heads")
    if num_attn_heads % num_kv_heads != 0:
        raise ConfigError(
            f"num_attention_heads ({num_attn_heads}) must be divisible by "
            f"num_key_value_heads ({num_kv_heads})"
        )
    _require_pos_int(text, "head_dim")
    linear_and_full_layers(text)

    if text.get("hidden_act", "silu") != "silu":
        raise ConfigError(
            f"hidden_act is {text.get('hidden_act')!r}; clover_moe requires 'silu'"
        )
    if text.get("attn_output_gate", True) is not True:
        raise ConfigError("clover_moe requires attn_output_gate = true")

    conv_k = text.get("linear_conv_kernel_dim", 4)
    if isinstance(conv_k, bool) or not isinstance(conv_k, int) or conv_k < 2:
        raise ConfigError(
            f"linear_conv_kernel_dim must be an integer >= 2, got {conv_k!r}"
        )

    num_shared = text.get("num_shared_experts", 1)
    if isinstance(num_shared, bool) or num_shared not in (0, 1):
        raise ConfigError(
            f"num_shared_experts must be 0 or 1, got {num_shared!r}"
        )

    block_size = text.get("block_size", 32)
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size <= 0:
        raise ConfigError(f"block_size must be a positive integer, got {block_size!r}")

    top_p = text.get("moe_block_coreset_top_p", 0.9)
    if (
        isinstance(top_p, bool)
        or not isinstance(top_p, (int, float))
        or not math.isfinite(top_p)
        or not (0.0 < float(top_p) <= 1.0)
    ):
        raise ConfigError(
            f"moe_block_coreset_top_p must be in (0, 1], got {top_p!r}"
        )


def _boundary_rules(bits: int | None) -> list[PrecisionRule]:
    """Rules for Clover embeddings and lm_head."""
    return [
        PrecisionRule("model.embed_tokens.weight", bits),
        PrecisionRule("lm_head.weight", bits),
    ]


def _trunk_rules(bits: int | None) -> list[PrecisionRule]:
    """Rules for Clover full-attention, linear-attention trunk, and shared experts."""
    return [
        PrecisionRule("model.layers.*.self_attn.q_proj.weight", bits),
        PrecisionRule("model.layers.*.self_attn.k_proj.weight", bits),
        PrecisionRule("model.layers.*.self_attn.v_proj.weight", bits),
        PrecisionRule("model.layers.*.self_attn.o_proj.weight", bits),
        PrecisionRule("model.layers.*.linear_attn.in_proj_qkv.weight", bits),
        PrecisionRule("model.layers.*.linear_attn.in_proj_z.weight", bits),
        PrecisionRule("model.layers.*.linear_attn.out_proj.weight", bits),
        PrecisionRule("model.layers.*.mlp.shared_expert.*_proj.weight", bits),
    ]


def build_dynamic_preset_rules(
    preset: str, num_hidden_layers: int | None = None
) -> tuple[int, tuple[PrecisionRule, ...]]:
    """Return `(base_bits, rules)` for a Clover dynamic precision preset."""
    del num_hidden_layers
    if preset == "q4-dynamic":
        # Routed experts at Q4G64; trunk (full attn, GDN qkv/z/out, shared expert)
        # at Q6G64; embed_tokens & lm_head at Q8G64; gates/BD-GDN/norms preserved.
        return 4, tuple([*_trunk_rules(6), *_boundary_rules(8)])
    if preset == "q5-dynamic":
        # Routed experts at Q5G64; trunk & boundary at Q8G64.
        return 5, tuple([*_trunk_rules(8), *_boundary_rules(8)])
    if preset == "q6-dynamic":
        # Routed experts at Q6G64; trunk & boundary at Q8G64.
        return 6, tuple([*_trunk_rules(8), *_boundary_rules(8)])
    # `q8-dynamic`: routed experts & trunk at Q8G64; embed_tokens & lm_head in BF16.
    return 8, tuple(_boundary_rules(None))


def build_preserve_sensitive_rules(tier: str) -> tuple[PrecisionRule, ...]:
    """Return BF16 (`bits=None`) rules for a Clover `--preserve-sensitive` tier.

    Note: `in_proj_a`, `in_proj_b`, `mlp.gate`, and `mlp.shared_expert_gate` are
    always preserved in full precision by `manifest_clover.toml`.
    """
    if tier == "gates":
        return (PrecisionRule("model.embed_tokens.weight", None),)
    if tier == "sensitive":
        return tuple(_boundary_rules(None))
    if tier == "trunk":
        return tuple([PrecisionRule("model.embed_tokens.weight", None), *_trunk_rules(None)])
    if tier == "non-expert":
        return tuple([*_boundary_rules(None), *_trunk_rules(None)])
    raise ValueError(
        f"unknown --preserve-sensitive tier '{tier}'; "
        f"expected one of {', '.join(PRESERVE_SENSITIVE_TIERS)}"
    )


def is_clover_zero_centered_norm(key: str) -> bool:
    """Return True when `key` is a zero-centered (`1 + w`) Clover backbone RMSNorm."""
    if key.endswith(".linear_attn.norm.weight"):
        return False
    return key == "model.norm.weight" or key.endswith(CLOVER_ZERO_CENTERED_NORM_SUFFIXES)


def source_uses_zero_centered_norms(
    weight_map: dict[str, str],
    headers: dict[str, SourceHeader],
    config: dict,
) -> bool:
    """Detect whether the source Clover checkpoint stores zero-centered `(1 + w)` norms.

    Raw HF Clover checkpoints store `linear_attn.conv1d.weight` in `[C, 1, K]` layout
    and fused `mlp.experts.gate_up_proj` / `down_proj`. Pre-sanitized MLX checkpoints
    store `conv1d.weight` in `[C, K, 1]` and `mlp.switch_mlp.*` (so `+1.0` must not
    be folded a second time).
    """
    for raw_key, shard_name in sorted(weight_map.items()):
        if raw_key.endswith(".linear_attn.conv1d.weight"):
            shape = headers[shard_name].entry(raw_key).shape
            if len(shape) == 3 and shape[1] == 1 and shape[2] > 1:
                return True
            if len(shape) == 3 and shape[1] > 1 and shape[2] == 1:
                return False
    if any(".mlp.experts." in key for key in weight_map):
        return True
    if any(".mlp.switch_mlp." in key for key in weight_map):
        return False
    return not isinstance(config.get("quantization"), dict)


def discover_clover_virtual_sources(
    source_dir: Path,
    weight_map: dict[str, str],
    headers: dict[str, SourceHeader],
    config: dict,
) -> dict[str, VirtualTensorSpec]:
    """Build canonical MLX `VirtualTensorSpec` records for every tensor in a Clover source.

    Handles:
    - Zero-centered norm detection & `+1.0` fold flag (strictly excluding `linear_attn.norm.weight`)
    - `linear_attn.conv1d.weight` `[C, 1, K] -> [C, K, 1]` transposition (leaving
      `linear_attn.conv_right_weight` untouched at `[C, 1, K - 1]`)
    - Streaming split-halves of `mlp.experts.gate_up_proj` (`[E, 2*I, H]`) into
      `mlp.switch_mlp.{gate_proj,up_proj}.weight` and rename of `mlp.experts.down_proj`
      into `mlp.switch_mlp.down_proj.weight` (plus unstacked `mlp.experts.{e}.*` stacking).
    """
    text_cfg = text_config_of(config)
    fold_norms = source_uses_zero_centered_norms(weight_map, headers, config)
    expected_experts = int(text_cfg["num_experts"])
    expected_inter = int(text_cfg["moe_intermediate_size"])
    expected_hidden = int(text_cfg["hidden_size"])

    entries_by_key: dict[str, tuple[str, SourceHeader, HeaderEntry]] = {}
    for raw_key, shard_name in sorted(weight_map.items()):
        header = headers[shard_name]
        entries_by_key[raw_key] = (shard_name, header, header.entry(raw_key))

    specs: dict[str, VirtualTensorSpec] = {}
    consumed: set[str] = set()
    unstacked_groups: dict[
        tuple[int, str], dict[int, tuple[str, str, SourceHeader, HeaderEntry]]
    ] = {}

    for key, (shard_name, header, entry) in sorted(entries_by_key.items()):
        if key.endswith(".mlp.experts.gate_up_proj") or key.endswith(
            ".mlp.experts.gate_up_proj.weight"
        ):
            base_mlp = key.split(".mlp.experts.gate_up_proj", 1)[0] + ".mlp"
            if len(entry.shape) != 3:
                raise CloverConvertError(
                    f"'{key}': expected 3D [E, 2*I, H] fused expert tensor, got {list(entry.shape)}"
                )
            num_experts, two_inter, in_features = entry.shape
            if two_inter % 2 != 0:
                raise CloverConvertError(
                    f"'{key}': fused gate_up dim {two_inter} must be even"
                )
            inter = two_inter // 2
            if (
                num_experts != expected_experts
                or inter != expected_inter
                or in_features != expected_hidden
            ):
                raise CloverConvertError(
                    f"'{key}': shape {list(entry.shape)} disagrees with config "
                    f"[{expected_experts}, {2 * expected_inter}, {expected_hidden}]"
                )
            item_bytes = _DTYPE_ITEM_BYTES.get(entry.dtype)
            if item_bytes is None:
                raise CloverConvertError(
                    f"'{key}': unsupported expert dtype '{entry.dtype}'"
                )
            row_bytes = in_features * item_bytes
            expert_stride = two_inter * row_bytes
            half_bytes = inter * row_bytes

            gate_segs = tuple(
                RowSliceSegment(
                    shard_name=shard_name,
                    shard_path=source_dir / shard_name,
                    header=header,
                    entry=entry,
                    byte_offset=e * expert_stride,
                    row_count=inter,
                    row_bytes=row_bytes,
                )
                for e in range(num_experts)
            )
            up_segs = tuple(
                RowSliceSegment(
                    shard_name=shard_name,
                    shard_path=source_dir / shard_name,
                    header=header,
                    entry=entry,
                    byte_offset=e * expert_stride + half_bytes,
                    row_count=inter,
                    row_bytes=row_bytes,
                )
                for e in range(num_experts)
            )
            gate_key = f"{base_mlp}.switch_mlp.gate_proj.weight"
            up_key = f"{base_mlp}.switch_mlp.up_proj.weight"
            split_nbytes = num_experts * half_bytes
            specs[gate_key] = VirtualTensorSpec(
                name=gate_key,
                dtype=entry.dtype,
                shape=(num_experts, inter, in_features),
                nbytes=split_nbytes,
                host_shard=shard_name,
                segments=gate_segs,
            )
            specs[up_key] = VirtualTensorSpec(
                name=up_key,
                dtype=entry.dtype,
                shape=(num_experts, inter, in_features),
                nbytes=split_nbytes,
                host_shard=shard_name,
                segments=up_segs,
            )
            consumed.add(key)
            continue

        if key.endswith(".mlp.experts.down_proj") or key.endswith(
            ".mlp.experts.down_proj.weight"
        ):
            base_mlp = key.split(".mlp.experts.down_proj", 1)[0] + ".mlp"
            if len(entry.shape) != 3:
                raise CloverConvertError(
                    f"'{key}': expected 3D [E, H, I] down_proj tensor, got {list(entry.shape)}"
                )
            num_experts, out_f, in_f = entry.shape
            if (
                num_experts != expected_experts
                or out_f != expected_hidden
                or in_f != expected_inter
            ):
                raise CloverConvertError(
                    f"'{key}': shape {list(entry.shape)} disagrees with config "
                    f"[{expected_experts}, {expected_hidden}, {expected_inter}]"
                )
            item_bytes = _DTYPE_ITEM_BYTES.get(entry.dtype)
            if item_bytes is None:
                raise CloverConvertError(
                    f"'{key}': unsupported expert dtype '{entry.dtype}'"
                )
            down_key = f"{base_mlp}.switch_mlp.down_proj.weight"
            specs[down_key] = VirtualTensorSpec(
                name=down_key,
                dtype=entry.dtype,
                shape=entry.shape,
                nbytes=entry.nbytes,
                host_shard=shard_name,
                segments=(
                    RowSliceSegment(
                        shard_name=shard_name,
                        shard_path=source_dir / shard_name,
                        header=header,
                        entry=entry,
                        byte_offset=0,
                        row_count=num_experts * out_f,
                        row_bytes=in_f * item_bytes,
                    ),
                ),
            )
            consumed.add(key)
            continue

        parsed_exp = _parse_unstacked_expert_key(key)
        if parsed_exp is not None:
            layer_idx, expert_idx, proj = parsed_exp
            unstacked_groups.setdefault((layer_idx, proj), {})[expert_idx] = (
                key,
                shard_name,
                header,
                entry,
            )
            consumed.add(key)

    if unstacked_groups:
        for (layer_idx, proj), by_eid in sorted(unstacked_groups.items()):
            missing = [e for e in range(expected_experts) if e not in by_eid]
            if missing:
                raise CloverConvertError(
                    f"layer {layer_idx} {proj}: missing expert index {missing[0]} "
                    f"(expected 0..{expected_experts - 1})"
                )
            segs: list[RowSliceSegment] = []
            common_dtype: str | None = None
            common_shape: tuple[int, int] | None = None
            total_bytes = 0
            host_shard = by_eid[0][1]
            for eid in range(expected_experts):
                ekey, s_name, hdr, entry = by_eid[eid]
                if len(entry.shape) != 2:
                    raise CloverConvertError(
                        f"'{ekey}': expected 2D expert weight, got {list(entry.shape)}"
                    )
                if common_dtype is None:
                    common_dtype = entry.dtype
                    common_shape = (entry.shape[0], entry.shape[1])
                elif entry.dtype != common_dtype or entry.shape != common_shape:
                    raise CloverConvertError(
                        f"'{ekey}': dtype/shape mismatch against expert 0"
                    )
                item_bytes = _DTYPE_ITEM_BYTES.get(entry.dtype)
                if item_bytes is None:
                    raise CloverConvertError(f"'{ekey}': unsupported dtype '{entry.dtype}'")
                segs.append(
                    RowSliceSegment(
                        shard_name=s_name,
                        shard_path=source_dir / s_name,
                        header=hdr,
                        entry=entry,
                        byte_offset=0,
                        row_count=entry.shape[0],
                        row_bytes=entry.shape[1] * item_bytes,
                    )
                )
                total_bytes += entry.nbytes
            assert common_dtype is not None and common_shape is not None
            stacked_key = f"model.layers.{layer_idx}.mlp.switch_mlp.{proj}.weight"
            specs[stacked_key] = VirtualTensorSpec(
                name=stacked_key,
                dtype=common_dtype,
                shape=(expected_experts, common_shape[0], common_shape[1]),
                nbytes=total_bytes,
                host_shard=host_shard,
                segments=tuple(segs),
            )

    for key, (shard_name, header, entry) in sorted(entries_by_key.items()):
        if key in consumed:
            continue
        out_shape = entry.shape
        transposed = should_transpose_conv1d(key, entry.shape)
        if transposed is not None:
            out_shape = transposed
        should_fold = fold_norms and is_clover_zero_centered_norm(key)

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
            shape=out_shape,
            nbytes=entry.nbytes,
            host_shard=shard_name,
            segments=(seg,),
            fold_norm_plus_one=should_fold,
            transpose_conv1d=transposed is not None,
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
    """Discover virtual canonical MLX sources for Clover checkpoints."""
    del error_cls
    return DiscoveredSources(
        virtual_tensors=discover_clover_virtual_sources(
            source, weight_map, headers, config
        )
    )


def postprocess_clover_runtime_files(
    source: Path, out: Path, copied: tuple[str, ...]
) -> tuple[str, ...]:
    """Ensure `chat_template.jinja` carries no HF-only `{% generation %}` extension tags."""
    del source
    jinja_path = out / "chat_template.jinja"
    if jinja_path.is_file():
        raw = jinja_path.read_text(encoding="utf-8")
        cleaned = strip_jinja_generation_tags(raw)
        if cleaned != raw and cleaned.strip():
            jinja_path.write_text(cleaned, encoding="utf-8")
    return copied


def check_emitted_tensors(all_tensors: dict) -> list[tuple[str, str, str]]:
    """Reject raw HF Clover expert tensors or un-transposed `conv1d.weight`."""
    findings: list[tuple[str, str, str]] = []
    for name, (shard_name, _, _, shape) in sorted(all_tensors.items()):
        if name.endswith(
            (
                ".mlp.experts.gate_up_proj",
                ".mlp.experts.gate_up_proj.weight",
                ".mlp.experts.down_proj",
                ".mlp.experts.down_proj.weight",
            )
        ):
            findings.append(
                (
                    shard_name,
                    name,
                    "raw HF Clover fused expert tensor leaked into converted output; "
                    "expected split switch_mlp.{gate_proj,up_proj,down_proj}.weight",
                )
            )
        elif (
            name.endswith(".linear_attn.conv1d.weight")
            and len(shape) == 3
            and shape[1] == 1
            and shape[2] > 1
        ):
            findings.append(
                (
                    shard_name,
                    name,
                    f"linear_attn.conv1d.weight has raw PyTorch shape {list(shape)}; "
                    f"expected transposed MLX shape [{shape[0]}, {shape[2]}, 1]",
                )
            )
    return findings


def _decode_float_tensor(payload: bytes, dtype: str, key: str) -> list[float]:
    if dtype == "BF16":
        if len(payload) % 2 != 0:
            raise CloverConvertError(f"'{key}': odd BF16 payload byte count {len(payload)}")
        count = len(payload) // 2
        return [bf16_u16_to_f32(u) for u in struct.unpack(f"<{count}H", payload)]
    if dtype == "F32":
        if len(payload) % 4 != 0:
            raise CloverConvertError(f"'{key}': unaligned F32 payload byte count {len(payload)}")
        count = len(payload) // 4
        return list(struct.unpack(f"<{count}f", payload))
    raise CloverConvertError(f"'{key}': unsupported norm dtype '{dtype}'")


def _check_clover_preserved_and_bd_gdn(
    cfg: dict, all_tensors: dict[str, tuple[str, str, int, tuple[int, ...]]]
) -> tuple[list[tuple[str, str, str]], list[str], list[str]]:
    """Validate required Clover BD-GDN, GDN, router, and RMSNorm tensors stay unquantized."""
    from ..reconcile import (
        BIASES_SUFFIX,
        SCALES_SUFFIX,
        UNDERSCORE_BIASES_SUFFIX,
        UNDERSCORE_SCALES_SUFFIX,
    )

    findings: list[tuple[str, str, str]] = []
    backbone_norm_keys: list[str] = []
    gdn_norm_keys: list[str] = []

    text = text_config_of(cfg)
    layer_types = text.get("layer_types")
    if not isinstance(layer_types, list) or not layer_types:
        return findings, backbone_norm_keys, gdn_norm_keys

    conv_k = text.get("linear_conv_kernel_dim", 4)
    has_vh = isinstance(text.get("linear_num_value_heads"), int)
    vh = text.get("linear_num_value_heads") if has_vh else None
    has_shared = int(text.get("num_shared_experts", 1)) == 1

    required_preserved: list[str] = ["model.norm.weight"]
    backbone_norm_keys.append("model.norm.weight")

    for idx, kind in enumerate(layer_types):
        lp = f"model.layers.{idx}"
        for ln in ("input_layernorm.weight", "post_attention_layernorm.weight"):
            k = f"{lp}.{ln}"
            required_preserved.append(k)
            backbone_norm_keys.append(k)

        required_preserved.append(f"{lp}.mlp.gate.weight")
        if has_shared:
            required_preserved.append(f"{lp}.mlp.shared_expert_gate.weight")

        if kind == "linear_attention":
            bd_keys = (
                f"{lp}.linear_attn.conv_right_weight",
                f"{lp}.linear_attn.bd_softmax_logit_scale",
                f"{lp}.linear_attn.bd_softmax_history_bias",
                f"{lp}.linear_attn.bd_softmax_history_c",
            )
            gdn_keys = (
                f"{lp}.linear_attn.conv1d.weight",
                f"{lp}.linear_attn.A_log",
                f"{lp}.linear_attn.dt_bias",
                f"{lp}.linear_attn.in_proj_a.weight",
                f"{lp}.linear_attn.in_proj_b.weight",
                f"{lp}.linear_attn.norm.weight",
            )
            required_preserved.extend(bd_keys)
            required_preserved.extend(gdn_keys)
            gdn_norm_keys.append(f"{lp}.linear_attn.norm.weight")
        elif kind == "full_attention":
            for qk in ("self_attn.q_norm.weight", "self_attn.k_norm.weight"):
                k = f"{lp}.{qk}"
                required_preserved.append(k)
                backbone_norm_keys.append(k)

        for proj in ("gate_proj", "up_proj", "down_proj"):
            sw_key = f"{lp}.mlp.switch_mlp.{proj}.weight"
            if sw_key not in all_tensors:
                findings.append(
                    (
                        "config.json",
                        sw_key,
                        f"missing required Clover MoE tensor '{sw_key}'",
                    )
                )

    for key in required_preserved:
        info = all_tensors.get(key)
        if info is None:
            findings.append(
                (
                    "config.json",
                    key,
                    f"missing required Clover full-precision tensor '{key}'",
                )
            )
            continue
        shard_name, dtype, _, shape = info
        if dtype not in _FULL_PRECISION_DTYPES:
            findings.append(
                (
                    shard_name,
                    key,
                    f"Clover preserved tensor '{key}' has dtype '{dtype}', "
                    "expected BF16 or F32 (must not be quantized)",
                )
            )
        base = key[: -len(".weight")] if key.endswith(".weight") else key
        for suffix in (
            SCALES_SUFFIX,
            BIASES_SUFFIX,
            UNDERSCORE_SCALES_SUFFIX,
            UNDERSCORE_BIASES_SUFFIX,
        ):
            companion = f"{base}{suffix}"
            if companion in all_tensors:
                findings.append(
                    (
                        shard_name,
                        key,
                        f"Clover preserved tensor '{key}' has unexpected quantized companion '{companion}'",
                    )
                )

        if key.endswith(".linear_attn.conv_right_weight"):
            if len(shape) != 3 or shape[1] != 1 or shape[2] != conv_k - 1:
                findings.append(
                    (
                        shard_name,
                        key,
                        f"conv_right_weight has shape {list(shape)}, expected [C, 1, {conv_k - 1}]",
                    )
                )
        elif key.endswith(
            (
                ".linear_attn.bd_softmax_logit_scale",
                ".linear_attn.bd_softmax_history_bias",
                ".linear_attn.bd_softmax_history_c",
            )
        ):
            if len(shape) != 1 or (vh is not None and shape[0] != vh):
                findings.append(
                    (
                        shard_name,
                        key,
                        f"BD-GDN scalar '{key}' has shape {list(shape)}, "
                        f"expected [{vh if vh is not None else 'V_heads'}]",
                    )
                )

    return findings, backbone_norm_keys, gdn_norm_keys


def _check_clover_norm_means(
    out: Path,
    all_tensors: dict[str, tuple[str, str, int, tuple[int, ...]]],
    backbone_norm_keys: list[str],
    gdn_norm_keys: list[str],
) -> list[tuple[str, str, str]]:
    """Verify sanitized Clover RMSNorm weights follow one-centered convention."""
    findings: list[tuple[str, str, str]] = []
    headers_cache: dict[str, SourceHeader] = {}

    def _read_norm_mean(key: str) -> float | None:
        info = all_tensors.get(key)
        if info is None:
            return None
        shard_name, dtype, _, _ = info
        if dtype not in _FULL_PRECISION_DTYPES:
            return None
        shard_path = out / shard_name
        if not shard_path.is_file():
            return None
        hdr = headers_cache.get(shard_name)
        if hdr is None:
            try:
                hdr = read_header(shard_path)
            except Exception as exc:  # noqa: BLE001
                findings.append((shard_name, key, f"cannot read shard header: {exc}"))
                return None
            headers_cache[shard_name] = hdr
        try:
            payload = read_payload(shard_path, hdr, hdr.entry(key))
            vals = _decode_float_tensor(payload, dtype, key)
        except Exception as exc:  # noqa: BLE001
            findings.append((shard_name, key, f"cannot decode RMSNorm payload: {exc}"))
            return None
        if not vals:
            findings.append((shard_name, key, "RMSNorm tensor is empty"))
            return None
        if not all(math.isfinite(v) for v in vals):
            findings.append((shard_name, key, f"RMSNorm '{key}' contains non-finite values"))
            return None
        return sum(vals) / len(vals)

    backbone_means: list[float] = []
    for key in backbone_norm_keys:
        mean = _read_norm_mean(key)
        if mean is not None:
            backbone_means.append(mean)

    if backbone_means:
        avg = sum(backbone_means) / len(backbone_means)
        if avg < 0.5:
            findings.append(
                (
                    "model.safetensors.index.json",
                    "RMSNorm",
                    f"Clover backbone RMSNorm aggregate mean {avg:.3f} < 0.50; "
                    "weights appear unsanitized zero-centered instead of one-centered",
                )
            )
        elif avg > 1.75 and sum(1 for m in backbone_means if m > 1.65) * 3 >= len(backbone_means) * 2:
            findings.append(
                (
                    "model.safetensors.index.json",
                    "RMSNorm",
                    f"Clover backbone RMSNorm aggregate mean {avg:.3f} > 1.75; "
                    "weights appear double-shifted",
                )
            )

    gdn_means: list[float] = []
    for key in gdn_norm_keys:
        mean = _read_norm_mean(key)
        if mean is not None:
            gdn_means.append(mean)

    if gdn_means:
        gdn_avg = sum(gdn_means) / len(gdn_means)
        if gdn_avg < 0.25:
            findings.append(
                (
                    "model.safetensors.index.json",
                    "linear_attn.norm.weight",
                    f"Clover linear_attn.norm.weight aggregate mean {gdn_avg:.3f} < 0.25",
                )
            )
        elif gdn_avg > 1.65 and sum(1 for m in gdn_means if m > 1.65) * 3 >= len(gdn_means) * 2:
            findings.append(
                (
                    "model.safetensors.index.json",
                    "linear_attn.norm.weight",
                    f"Clover linear_attn.norm.weight aggregate mean {gdn_avg:.3f} > 1.65; "
                    "GDN output norm appears double-shifted (+1.0)",
                )
            )

    return findings


def _check_clover_runtime_integrity(out: Path) -> list[tuple[str, str, str]]:
    """Verify `generation_config.json`, `chat_template.jinja`, `tokenizer.json`, and `tokenizer_config.json`."""
    findings: list[tuple[str, str, str]] = []

    gen_path = out / "generation_config.json"
    if not gen_path.is_file():
        findings.append(("generation_config.json", "", "missing required Clover generation_config.json"))
    else:
        try:
            gen = json.loads(gen_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            findings.append(("generation_config.json", "", f"generation_config.json is unreadable: {exc}"))
        else:
            if not isinstance(gen, dict):
                findings.append(("generation_config.json", "", "generation_config.json is not a JSON object"))
            else:
                eos = gen.get("eos_token_id")
                eos_ok = (
                    (isinstance(eos, int) and not isinstance(eos, bool))
                    or (
                        isinstance(eos, list)
                        and len(eos) > 0
                        and all(isinstance(v, int) and not isinstance(v, bool) for v in eos)
                    )
                )
                if not eos_ok:
                    findings.append(
                        ("generation_config.json", "eos_token_id", f"invalid eos_token_id {eos!r}")
                    )
                max_new = gen.get("max_new_tokens")
                if max_new is not None and (
                    isinstance(max_new, bool) or not isinstance(max_new, int) or max_new <= 0
                ):
                    findings.append(
                        ("generation_config.json", "max_new_tokens", f"invalid max_new_tokens {max_new!r}")
                    )
                temp = gen.get("temperature")
                if temp is not None and (
                    isinstance(temp, bool)
                    or not isinstance(temp, (int, float))
                    or not math.isfinite(temp)
                    or temp < 0
                ):
                    findings.append(
                        ("generation_config.json", "temperature", f"invalid temperature {temp!r}")
                    )
                top_p = gen.get("top_p")
                if top_p is not None and (
                    isinstance(top_p, bool)
                    or not isinstance(top_p, (int, float))
                    or not math.isfinite(top_p)
                    or not (0.0 < float(top_p) <= 1.0)
                ):
                    findings.append(("generation_config.json", "top_p", f"invalid top_p {top_p!r}"))
                rep_pen = gen.get("repetition_penalty")
                if rep_pen is not None and (
                    isinstance(rep_pen, bool)
                    or not isinstance(rep_pen, (int, float))
                    or not math.isfinite(rep_pen)
                    or rep_pen <= 0
                ):
                    findings.append(
                        ("generation_config.json", "repetition_penalty", f"invalid repetition_penalty {rep_pen!r}")
                    )

    jinja_path = out / "chat_template.jinja"
    if not jinja_path.is_file():
        findings.append(("chat_template.jinja", "", "missing required Clover chat_template.jinja"))
    else:
        try:
            tpl = jinja_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            findings.append(("chat_template.jinja", "", f"chat_template.jinja is unreadable: {exc}"))
        else:
            if not tpl.strip():
                findings.append(("chat_template.jinja", "", "chat_template.jinja is empty"))
            elif _GENERATION_TAG_PRESENT_RE.search(tpl):
                findings.append(
                    (
                        "chat_template.jinja",
                        "",
                        "chat_template.jinja contains unsupported HF '{% generation %}' extension tags",
                    )
                )
            else:
                try:
                    jinja2 = importlib.import_module("jinja2")
                except ImportError:
                    jinja2 = None
                if jinja2 is not None:
                    try:
                        jinja2.Environment().parse(tpl)
                    except Exception as exc:  # noqa: BLE001
                        findings.append(
                            ("chat_template.jinja", "", f"chat_template.jinja syntax error: {exc}")
                        )

    tok_path = out / "tokenizer.json"
    if not tok_path.is_file():
        findings.append(("tokenizer.json", "", "missing required Clover tokenizer.json"))
    else:
        try:
            tok = json.loads(tok_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            findings.append(("tokenizer.json", "", f"tokenizer.json is unreadable: {exc}"))
        else:
            if not isinstance(tok, dict) or not isinstance(tok.get("model"), dict) or not tok["model"]:
                findings.append(
                    (
                        "tokenizer.json",
                        "model",
                        "tokenizer.json must be a JSON object with a non-empty 'model' section",
                    )
                )

    tok_cfg_path = out / "tokenizer_config.json"
    if not tok_cfg_path.is_file():
        findings.append(("tokenizer_config.json", "", "missing required Clover tokenizer_config.json"))
    else:
        try:
            tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            findings.append(("tokenizer_config.json", "", f"tokenizer_config.json is unreadable: {exc}"))
        else:
            if not isinstance(tok_cfg, dict):
                findings.append(("tokenizer_config.json", "", "tokenizer_config.json is not a JSON object"))

    return findings


def validate_clover_output(
    out: Path,
    cfg: dict,
    all_tensors: dict[str, tuple[str, str, int, tuple[int, ...]]],
) -> list[tuple[str, str, str]]:
    """Run Clover-specific structural, BD-GDN, RMSNorm, and runtime-file checks."""
    findings: list[tuple[str, str, str]] = []
    try:
        validate_clover_config(cfg)
    except ConfigError as exc:
        findings.append(("config.json", "", str(exc)))

    tensor_findings, backbone_norms, gdn_norms = _check_clover_preserved_and_bd_gdn(
        cfg, all_tensors
    )
    findings.extend(tensor_findings)
    findings.extend(_check_clover_norm_means(out, all_tensors, backbone_norms, gdn_norms))
    findings.extend(_check_clover_runtime_integrity(out))
    return findings


def build_clover_profile(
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
    """Build the model profile for a `clover_moe` checkpoint."""
    del mtp
    text = text_config_of(config)
    linear_layers, full_layers = linear_and_full_layers(text)
    text_summary: dict = {
        "model_type": text.get("model_type", config["model_type"]),
        "num_hidden_layers": int(text["num_hidden_layers"]),
        "linear_attention_layers": linear_layers,
        "full_attention_layers": full_layers,
        "hidden_size": int(text["hidden_size"]),
        "moe_intermediate_size": int(text["moe_intermediate_size"]),
        "shared_expert_intermediate_size": text.get("shared_expert_intermediate_size"),
        "num_experts": int(text["num_experts"]),
        "num_experts_per_tok": int(text["num_experts_per_tok"]),
        "num_shared_experts": int(text.get("num_shared_experts", 1)),
        "num_attention_heads": int(text["num_attention_heads"]),
        "num_key_value_heads": int(text["num_key_value_heads"]),
        "head_dim": int(text["head_dim"]),
        "block_size": int(text.get("block_size", 32)),
        "moe_block_coreset_enabled": bool(text.get("moe_block_coreset_enabled", True)),
        "moe_block_coreset_top_p": float(text.get("moe_block_coreset_top_p", 0.9)),
        "vocab_size": int(text["vocab_size"]),
        "tie_word_embeddings": bool(text.get("tie_word_embeddings", False)),
    }

    profile_doc = base_profile_doc(
        config,
        metadata,
        weight_map,
        crate_path=CLOVER_CRATE_PATH,
        text_summary=text_summary,
        alignment=alignment,
        classification=classification,
        runtime_files=runtime_files,
        speculator=speculator,
        drafter=drafter,
        preserve_sensitive=preserve_sensitive,
    )
    profile_doc["norm_weight_centering"] = "one_centered"
    return profile_doc


ADAPTER = ModelAdapter(
    name="clover",
    model_type=CLOVER_MODEL_TYPE,
    model_types=(CLOVER_MODEL_TYPE,),
    architectures=(CLOVER_ARCHITECTURE,),
    crate_path=CLOVER_CRATE_PATH,
    manifest_path=CLOVER_MANIFEST_PATH,
    quantized_classes=CLOVER_QUANTIZED_CLASSES,
    allows_manifest_exclude=True,
    build_dynamic_preset_rules=build_dynamic_preset_rules,
    build_preserve_sensitive_rules=build_preserve_sensitive_rules,
    validate_config=validate_clover_config,
    build_profile=build_clover_profile,
    runtime_files_for_config=runtime_files_for_config,
    postprocess_runtime_files=postprocess_clover_runtime_files,
    supports_hadamard=False,
    supports_awq=False,
    supports_mtp=False,
    mtp_unsupported_reason=f"unsupported architecture ({CLOVER_MODEL_TYPE})",
    discover_sources=discover_sources,
    check_emitted_tensors=check_emitted_tensors,
    validate_output=validate_clover_output,
    default_source_repo=CLOVER_SOURCE_REPO,
    default_license=CLOVER_DEFAULT_LICENSE,
    card_preserved_items=(
        "`BD-GDN` (`conv_right_weight`, `bd_softmax_*`)",
        "MoE routers (`mlp.gate`, `shared_expert_gate`)",
        "`A_log`",
        "`dt_bias`",
        "`conv1d`",
        "`in_proj_a`/`in_proj_b`",
    ),
    include_mlx_framework_tag=False,
)
