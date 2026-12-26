"""Mistral Large 5 (`mistral_large5`) model adapter, Megatron-to-MLX fold, and Tekken synthesis.

Converts Mistral Megatron checkpoints (`params.json` +
`consolidated.safetensors.index.json` + `tekken.json`) as well as canonical
HF/MLX `mistral_large5` checkpoints into validated MLX-compatible packages:

- Deterministically folds Megatron's `hybrid_layer_pattern` (72 sublayers:
  32 GDP `M`, 8 Sparse-MQA `*`, 28 LatentMoE `E`, 4 dense FFN `-`) into 40
  canonical `language_model.model.layers.{0..39}.*` layers with
  `layer_types` (`linear_attention` / `full_attention`) and
  `ffn_layer_types` (`moe` / `dense` / `none`).
- Streamingly stacks per-expert native OCP `MXFP4` weights (`U8` packed E2M1
  nibbles + `U8` per-32 `UE8M0` scales) into canonical MLX
  `U32 [E, out, in / 8]` + `U8 [E, out, in / 32]` (`mode = "mxfp4"`,
  `bits = 4`, `group_size = 32`, no `.biases`), rejecting `UE8M0 == 0xFF`
  without ever dequantizing or re-quantizing routed experts.
- Applies optional upstream `qscale_weight` block-32 FP8 E4M3FN rounding on
  non-expert `BF16` trunk weights before affine quantization.
- Preserves 30-layer Pixtral vision (`vision_tower.*` +
  `multi_modal_projector.*`), sensitive routers, norms, wide-residual
  parameters, and depthwise conv weights in `BF16`/`F32`.
- Synthesizes a portable Hugging Face `tokenizer.json` (zero
  `trust_remote_code`, preserving all `1,000` Tekken special slots `0..999`
  including `mask_token_id = 999` and the exact `+1000` BPE rank offset),
  `tokenizer_config.json`, pure-Jinja2 `chat_template.jinja`,
  `preprocessor_config.json`, and `processor_config.json` from `tekken.json`.
- Preserves `LICENSE.md` verbatim when present in the source directory.

Pure Python 3.11+ standard library only (optional lazy `numpy` acceleration
for FP8 rounding).
"""

from __future__ import annotations

import base64
import importlib
import json
import math
import re
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..nvfp4 import FP8_E4M3_LUT, f32_to_fp8_e4m3, fp8_e4m3_to_f32
from ..quantize import BF16_ITEM_BYTES, bf16_u16_to_f32, f32_to_bf16_u16
from ..reader import HeaderEntry, SourceHeader, read_payload
from . import (
    CONVERT_ROOT,
    PREPROCESSOR_CONFIG_NAME,
    PRESERVE_SENSITIVE_TIERS,
    PROCESSOR_CONFIG_NAME,
    ConfigError,
    DiscoveredSources,
    ModelAdapter,
    Mxfp4PassthroughSpec,
    PrecisionRule,
    base_profile_doc,
    linear_and_full_layers,
    text_config_of,
)
from .qwen4 import RowSliceSegment, VirtualTensorSpec

MISTRAL_LARGE5_ARCHITECTURE = "MistralLarge5ForConditionalGeneration"
MISTRAL_LARGE5_TEXT_ONLY_ARCHITECTURE = "MistralLarge5ForCausalLM"
MISTRAL_LARGE5_MODEL_TYPE = "mistral_large5"
MISTRAL_LARGE5_CRATE_PATH = "crates/models/mistral_large5"
MISTRAL_LARGE5_DEFAULT_SOURCE_REPO = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
MISTRAL_LARGE5_DEFAULT_LICENSE = "other"
MISTRAL_LARGE5_LICENSE_FILE = "LICENSE.md"

MISTRAL_LARGE5_MANIFEST_PATH = CONVERT_ROOT / "manifest_mistral_large5.toml"
MISTRAL_LARGE5_QUANTIZED_CLASSES = (
    "moe_expert_projection",
    "attention_projection",
    "ffn_and_moe_projection",
    "embedding_and_head",
)

MISTRAL_LARGE5_REQUIRED_TEXT_FIELDS = (
    "num_hidden_layers",
    "hidden_size",
    "vocab_size",
    "layer_types",
    "ffn_layer_types",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "n_routed_experts",
    "num_experts_per_tok",
    "moe_latent_size",
)

MISTRAL_LARGE5_REQUIRED_RUNTIME_FILES: tuple[str, ...] = ()
MISTRAL_LARGE5_OPTIONAL_RUNTIME_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "preprocessor_config.json",
    "processor_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "LICENSE.md",
)

MXFP4_MODE = "mxfp4"
MXFP4_BITS = 4
MXFP4_GROUP_SIZE = 32
QSCALE_FP8_BLOCK_SIZE = 32

DEFAULT_TEKKEN_NUM_SPECIAL_TOKENS = 1000
DEFAULT_TEKKEN_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)

# Pure-Jinja2 chat template for Mistral 5 (`[SYSTEM_PROMPT]`, `[AVAILABLE_TOOLS]`,
# `[MODEL_SETTINGS]`, `[INST]`, `[IMG]`, `[THINK]...[/THINK]`,
# `[TOOL_CALLS]<name>[ARGS]<json>`, `[TOOL_RESULTS]...[/TOOL_RESULTS]`).
DEFAULT_MISTRAL_LARGE5_CHAT_TEMPLATE = r"""{{- bos_token -}}
{%- set effort = reasoning_effort | default('high') -%}
{%- if effort in ('none', 'minimal') -%}
    {%- set effort = 'low' -%}
{%- endif -%}
{%- set system_parts = [] -%}
{%- for msg in messages -%}
    {%- if msg.get('role') == 'system' -%}
        {%- if msg.get('content') is string -%}
            {%- set _ = system_parts.append(msg['content']) -%}
        {%- elif msg.get('content') is iterable -%}
            {%- for part in msg['content'] -%}
                {%- if part is mapping and part.get('type') == 'text' -%}
                    {%- set _ = system_parts.append(part.get('text', '')) -%}
                {%- endif -%}
            {%- endfor -%}
        {%- endif -%}
    {%- endif -%}
{%- endfor -%}
{%- if system_parts -%}
    {{- '[SYSTEM_PROMPT]' ~ (system_parts | join('\n\n')) ~ '[/SYSTEM_PROMPT]' -}}
{%- endif -%}
{%- if tools -%}
    {{- '[AVAILABLE_TOOLS]' ~ (tools | tojson) ~ '[/AVAILABLE_TOOLS]' -}}
{%- endif -%}
{{- '[MODEL_SETTINGS]' ~ ({'reasoning_effort': effort} | tojson) ~ '[/MODEL_SETTINGS]' -}}
{%- for msg in messages -%}
    {%- set role = msg.get('role') -%}
    {%- if role == 'system' -%}
    {%- elif role == 'user' -%}
        {{- '[INST]' -}}
        {%- set content = msg.get('content') -%}
        {%- if content is string -%}
            {{- content -}}
        {%- elif content is iterable -%}
            {%- for part in content -%}
                {%- if part is string -%}
                    {{- part -}}
                {%- elif part.get('type') == 'text' -%}
                    {{- part.get('text', '') -}}
                {%- elif part.get('type') in ('image', 'image_url') -%}
                    {{- '[IMG]' -}}
                {%- endif -%}
            {%- endfor -%}
        {%- endif -%}
        {{- '[/INST]' -}}
    {%- elif role == 'assistant' -%}
        {%- set reasoning = msg.get('reasoning_content') or msg.get('reasoning') -%}
        {%- if reasoning -%}
            {{- '[THINK]' ~ reasoning ~ '[/THINK]' -}}
        {%- endif -%}
        {%- if msg.get('content') -%}
            {{- msg['content'] -}}
        {%- endif -%}
        {%- if msg.get('tool_calls') -%}
            {%- for call in msg['tool_calls'] -%}
                {%- set fn = call.get('function', call) -%}
                {%- set fn_name = fn.get('name', '') -%}
                {%- set fn_args = fn.get('arguments', {}) -%}
                {%- set args_json = fn_args if fn_args is string else (fn_args | tojson) -%}
                {{- '[TOOL_CALLS]' ~ fn_name ~ '[ARGS]' ~ args_json -}}
            {%- endfor -%}
        {%- endif -%}
        {{- eos_token -}}
    {%- elif role == 'tool' -%}
        {%- set content = msg.get('content', '') -%}
        {%- set body = content if content is string else (content | tojson) -%}
        {{- '[TOOL_RESULTS]' ~ body ~ '[/TOOL_RESULTS]' -}}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {%- if effort != 'low' -%}
        {{- '[THINK]' -}}
    {%- endif -%}
{%- endif -%}
"""


class MistralLarge5ConvertError(Exception):
    """A Mistral Large 5 checkpoint violates expected layout or config invariants."""


@dataclass(frozen=True)
class FoldedLayerSpec:
    """One folded canonical layer produced from Megatron's `hybrid_layer_pattern`."""

    layer_idx: int
    attn_sublayer: int
    attn_type: str  # "linear_attention" | "full_attention"
    ffn_sublayer: int | None
    ffn_type: str  # "moe" | "dense" | "none"


def parse_hybrid_layer_pattern(
    pattern: str,
) -> tuple[tuple[FoldedLayerSpec, ...], list[str], list[str]]:
    """Fold Megatron `hybrid_layer_pattern` into canonical layers, `layer_types`, and `ffn_layer_types`.

    Each attention symbol (`M` = GDP linear attention, `*` = Sparse-MQA full
    attention) starts a new folded layer. An immediately following FFN symbol
    (`E` = LatentMoE, `-` = dense FFN) is attached to that folded layer;
    otherwise `ffn_layer_type = "none"`.
    """
    if not isinstance(pattern, str) or not pattern:
        raise ConfigError("hybrid_layer_pattern must be a non-empty string")

    folded: list[FoldedLayerSpec] = []
    layer_types: list[str] = []
    ffn_layer_types: list[str] = []

    idx = 0
    total = len(pattern)
    while idx < total:
        sym = pattern[idx]
        if sym == "M":
            attn_type = "linear_attention"
        elif sym == "*":
            attn_type = "full_attention"
        else:
            raise ConfigError(
                f"hybrid_layer_pattern[{idx}] = {sym!r} is not an attention symbol ('M' or '*')"
            )
        attn_sublayer = idx
        idx += 1

        ffn_sublayer: int | None = None
        ffn_type = "none"
        if idx < total and pattern[idx] in ("E", "-"):
            ffn_sublayer = idx
            ffn_type = "moe" if pattern[idx] == "E" else "dense"
            idx += 1

        layer_idx = len(folded)
        folded.append(
            FoldedLayerSpec(
                layer_idx=layer_idx,
                attn_sublayer=attn_sublayer,
                attn_type=attn_type,
                ffn_sublayer=ffn_sublayer,
                ffn_type=ffn_type,
            )
        )
        layer_types.append(attn_type)
        ffn_layer_types.append(ffn_type)

    return tuple(folded), layer_types, ffn_layer_types


def is_mistral_large5_params(document: dict) -> bool:
    """Return True when a Megatron `params.json` dict describes `mistral_large5`."""
    if not isinstance(document, dict):
        return False
    if "architectures" in document or document.get("model_type") == MISTRAL_LARGE5_MODEL_TYPE:
        return False
    has_pattern = isinstance(document.get("hybrid_layer_pattern"), str) and bool(
        document.get("hybrid_layer_pattern")
    )
    residual = document.get("residual")
    has_wide_res = (
        isinstance(document.get("num_residual_streams"), int)
        or isinstance(document.get("wide_residual"), dict)
        or (isinstance(residual, dict) and isinstance(residual.get("wide_residual"), dict))
    )
    has_moe = isinstance(document.get("moe"), dict)
    return has_pattern and (has_wide_res or has_moe)


def synthesize_config_from_params(params: dict) -> dict:
    """Convert a Mistral Megatron `params.json` into canonical HF/MLX `mistral_large5` `config.json`."""
    if not is_mistral_large5_params(params):
        raise ConfigError("params.json does not describe a mistral_large5 checkpoint")

    pattern = params["hybrid_layer_pattern"]
    _, layer_types, ffn_layer_types = parse_hybrid_layer_pattern(pattern)

    moe = params.get("moe") if isinstance(params.get("moe"), dict) else {}
    residual_block = (
        params.get("residual") if isinstance(params.get("residual"), dict) else {}
    )
    wide_res = (
        params.get("wide_residual")
        if isinstance(params.get("wide_residual"), dict)
        else (
            residual_block.get("wide_residual")
            if isinstance(residual_block.get("wide_residual"), dict)
            else {}
        )
    )
    retention = (
        wide_res.get("retention") if isinstance(wide_res.get("retention"), dict) else {}
    )
    linear = (
        params.get("linear_attention")
        if isinstance(params.get("linear_attention"), dict)
        else (params.get("gdp") if isinstance(params.get("gdp"), dict) else {})
    )
    linear_decay = (
        linear.get("decay") if isinstance(linear.get("decay"), dict) else {}
    )
    dsa = (
        params.get("dsa")
        if isinstance(params.get("dsa"), dict)
        else (params.get("indexer") if isinstance(params.get("indexer"), dict) else {})
    )
    mtp = params.get("mtp") if isinstance(params.get("mtp"), dict) else None
    mtp_dsa = (
        mtp.get("dsa") if isinstance(mtp, dict) and isinstance(mtp.get("dsa"), dict) else {}
    )
    vision_enc = (
        params.get("vision_encoder")
        if isinstance(params.get("vision_encoder"), dict)
        else None
    )

    hidden_size = int(params.get("dim", params.get("hidden_size", 3072)))
    vocab_size = int(params.get("vocab_size", 262144))
    head_dim = int(params.get("head_dim") if params.get("head_dim") is not None else 256)
    v_head_dim_raw = params.get("v_head_dim")
    v_head_dim = int(head_dim if v_head_dim_raw is None else v_head_dim_raw)
    num_heads = int(params.get("n_heads", params.get("num_attention_heads", 16)))
    num_kv_heads = int(params.get("n_kv_heads", params.get("num_key_value_heads", 1)))
    intermediate_size = int(
        params.get("hidden_dim", params.get("intermediate_size", 12288))
    )

    num_streams = int(
        params.get(
            "num_residual_streams",
            wide_res.get("num_residuals", wide_res.get("num_residual_streams", 3)),
        )
    )
    max_forget = float(
        params.get(
            "wide_residual_max_forget",
            retention.get("max_forget", wide_res.get("max_forget", 0.1)),
        )
    )

    linear_heads = int(
        params.get(
            "linear_num_key_heads",
            linear.get(
                "n_qk_heads",
                linear.get("n_heads", linear.get("num_heads", 24)),
            ),
        )
    )
    linear_v_heads = int(
        params.get(
            "linear_num_value_heads",
            linear.get("n_v_heads", linear_heads),
        )
    )
    linear_dk = int(
        params.get(
            "linear_key_head_dim",
            linear.get("qk_head_dim", linear.get("key_head_dim", 128)),
        )
    )
    linear_dv = int(
        params.get(
            "linear_value_head_dim",
            linear.get("v_head_dim", linear.get("value_head_dim", 64)),
        )
    )
    linear_householder = int(
        params.get(
            "linear_num_householder",
            linear.get("num_householder", 3),
        )
    )
    linear_conv_kernel = int(
        params.get(
            "linear_conv_kernel_dim",
            linear.get("conv_kernel_size", 4),
        )
    )
    linear_decay_lb = (
        params["linear_decay_lower_bound"]
        if "linear_decay_lower_bound" in params
        else linear_decay.get("lower_bound", None)
    )

    n_routed_experts = int(
        moe.get("num_experts", moe.get("n_routed_experts", 512))
    )
    num_experts_per_tok = int(
        moe.get("num_experts_per_tok", moe.get("top_k", 10))
    )
    moe_latent_size = int(
        moe.get(
            "expert_latent_dim",
            moe.get("latent_size", moe.get("moe_latent_size", 768)),
        )
    )
    moe_intermediate_size = int(
        moe.get("expert_hidden_dim", moe.get("moe_intermediate_size", 4096))
    )
    n_shared_experts = int(moe.get("num_shared_experts", moe.get("n_shared_experts", 1)))
    routed_scaling_factor = float(
        moe.get("routed_scale", moe.get("routed_scaling_factor", 3.16))
    )
    renorm_strategy = str(moe.get("renorm_strategy", "")).strip().upper()
    if renorm_strategy == "NORMALIZED_SIGMOID":
        scoring_func = "sigmoid"
        norm_topk_prob = True
    else:
        scoring_func = str(moe.get("scoring_func", "sigmoid"))
        norm_topk_prob = bool(moe.get("norm_topk_prob", True))

    clamp_scale = float(
        params.get(
            "squared_relu_tanh_clamp_scale",
            params.get(
                "activation_tanh_clamp_scale",
                moe.get("activation_tanh_clamp_scale", 16.0),
            ),
        )
    )

    index_topk = int(params.get("index_topk", dsa.get("topk", dsa.get("index_topk", 2048))))
    index_n_heads = int(
        params.get("index_n_heads", dsa.get("n_heads", dsa.get("index_n_heads", 4)))
    )
    index_head_dim = int(
        params.get("index_head_dim", dsa.get("head_dim", dsa.get("index_head_dim", 128)))
    )
    indexer_norm_eps = float(
        params.get("indexer_norm_eps", dsa.get("norm_eps", 1e-6))
    )

    text_cfg: dict[str, Any] = {
        "model_type": MISTRAL_LARGE5_MODEL_TYPE,
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "num_hidden_layers": len(layer_types),
        "hybrid_layer_pattern": pattern,
        "layer_types": layer_types,
        "ffn_layer_types": ffn_layer_types,
        "intermediate_size": intermediate_size,
        "moe_intermediate_size": moe_intermediate_size,
        "moe_latent_size": moe_latent_size,
        "n_routed_experts": n_routed_experts,
        "num_experts_per_tok": num_experts_per_tok,
        "n_shared_experts": n_shared_experts,
        "routed_scaling_factor": routed_scaling_factor,
        "scoring_func": scoring_func,
        "norm_topk_prob": norm_topk_prob,
        "use_load_balancing_bias": bool(moe.get("use_load_balancing_bias", True)),
        "router_bias_space": str(moe.get("router_bias_space", "score")),
        "shortcut_moe_pos1": bool(moe.get("shortcut_moe_pos1", True)),
        "activation_tanh_clamp_scale": clamp_scale,
        "num_residual_streams": num_streams,
        "wide_residual_max_forget": max_forget,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "v_head_dim": v_head_dim,
        "linear_num_key_heads": linear_heads,
        "linear_num_value_heads": linear_v_heads,
        "linear_key_head_dim": linear_dk,
        "linear_value_head_dim": linear_dv,
        "linear_num_householder": linear_householder,
        "linear_conv_kernel_dim": linear_conv_kernel,
        "linear_decay_lower_bound": linear_decay_lb,
        "index_topk": index_topk,
        "index_n_heads": index_n_heads,
        "index_head_dim": index_head_dim,
        "indexer_norm_eps": indexer_norm_eps,
        "rms_norm_eps": float(params.get("norm_eps", params.get("rms_norm_eps", 1e-5))),
        "max_position_embeddings": int(
            params.get("max_seq_len", params.get("max_position_embeddings", 1048576))
        ),
        "tie_word_embeddings": bool(params.get("tie_word_embeddings", False)),
        "unemb_logits_in_fp32": bool(params.get("unemb_logits_in_fp32", True)),
        "bos_token_id": int(params.get("bos_token_id", 1)),
        "eos_token_id": int(params.get("eos_token_id", 2)),
        "pad_token_id": int(params.get("pad_token_id", 11)),
    }

    if mtp is not None or int(params.get("num_nextn_predict_layers", 0)) > 0:
        mtp_layers = int(
            (mtp or {}).get(
                "n_layers",
                (mtp or {}).get(
                    "num_layers",
                    (mtp or {}).get(
                        "num_nextn_predict_layers",
                        params.get("num_nextn_predict_layers", 1),
                    ),
                ),
            )
        )
        mtp_topk = int(
            mtp_dsa.get("topk", (mtp or {}).get("index_topk", index_topk))
        )
        mtp_dsa_out = dict(mtp_dsa) if isinstance(mtp_dsa, dict) and mtp_dsa else {
            "topk": mtp_topk,
            "n_heads": int(text_cfg["index_n_heads"]),
            "head_dim": int(text_cfg["index_head_dim"]),
            "norm_eps": float(text_cfg["indexer_norm_eps"]),
        }
        text_cfg["num_nextn_predict_layers"] = mtp_layers
        text_cfg["mtp_num_hidden_layers"] = mtp_layers
        text_cfg["mtp_config"] = {
            "n_layers": mtp_layers,
            "num_nextn_predict_layers": mtp_layers,
            "depth": int((mtp or {}).get("depth", 3)),
            "norm_strategy": str((mtp or {}).get("norm_strategy", "megatron")),
            "is_moe": bool((mtp or {}).get("is_moe", True)),
            "shortcut_moe": bool((mtp or {}).get("shortcut_moe", True)),
            "nope": str((mtp or {}).get("nope", "nope")),
            "index_topk": mtp_topk,
            "dsa": mtp_dsa_out,
        }

    is_vlm = vision_enc is not None
    arch = (
        MISTRAL_LARGE5_ARCHITECTURE
        if is_vlm
        else MISTRAL_LARGE5_TEXT_ONLY_ARCHITECTURE
    )
    out_cfg: dict[str, Any] = {
        "architectures": [arch],
        "model_type": MISTRAL_LARGE5_MODEL_TYPE,
        "text_config": text_cfg,
    }
    if vision_enc is not None:
        spatial_merge = int(
            vision_enc.get(
                "spatial_merge_size",
                params.get("spatial_merge_size", 2),
            )
        )
        v_hidden = int(vision_enc.get("hidden_size", 2048))
        v_heads = int(vision_enc.get("num_attention_heads", 16))
        v_head_dim_val = int(vision_enc.get("head_dim", v_hidden // max(1, v_heads)))
        out_cfg["vision_config"] = {
            "model_type": str(vision_enc.get("model_type", "pixtral")),
            "hidden_size": v_hidden,
            "intermediate_size": int(vision_enc.get("intermediate_size", 6144)),
            "num_hidden_layers": int(vision_enc.get("num_hidden_layers", 30)),
            "num_attention_heads": v_heads,
            "head_dim": v_head_dim_val,
            "patch_size": int(vision_enc.get("patch_size", 14)),
            "image_size": int(
                vision_enc.get(
                    "max_image_size", vision_enc.get("image_size", 1540)
                )
            ),
            "spatial_merge_size": spatial_merge,
            "rope_theta": float(vision_enc.get("rope_theta", 10000.0)),
            "hidden_act": str(vision_enc.get("hidden_act", "silu")),
            "adapter_bias": bool(vision_enc.get("adapter_bias", False)),
        }
        out_cfg["spatial_merge_size"] = spatial_merge
        out_cfg["image_token_index"] = int(
            vision_enc.get(
                "image_token_id",
                vision_enc.get("image_token_index", params.get("image_token_index", 10)),
            )
        )
        out_cfg["image_break_token_id"] = int(
            vision_enc.get(
                "image_break_token_id", params.get("image_break_token_id", 12)
            )
        )
        out_cfg["image_end_token_id"] = int(
            vision_enc.get(
                "image_end_token_id", params.get("image_end_token_id", 13)
            )
        )
    return out_cfg


def is_mistral_large5_config(config: dict) -> bool:
    """Return True when `config` describes a `mistral_large5` checkpoint."""
    if not isinstance(config, dict):
        return False
    if config.get("model_type") == MISTRAL_LARGE5_MODEL_TYPE:
        return True
    archs = config.get("architectures")
    if isinstance(archs, list) and len(archs) == 1 and archs[0] in (
        MISTRAL_LARGE5_ARCHITECTURE,
        MISTRAL_LARGE5_TEXT_ONLY_ARCHITECTURE,
    ):
        return True
    return is_mistral_large5_params(config)


def validate_mistral_large5_config(document: dict) -> None:
    """Validate a canonical HF/MLX `mistral_large5` `config.json` document."""
    if document.get("model_type") != MISTRAL_LARGE5_MODEL_TYPE:
        raise ConfigError(
            f"model_type is {document.get('model_type')!r}; expected "
            f"{MISTRAL_LARGE5_MODEL_TYPE!r}"
        )
    text = text_config_of(document)
    for field in MISTRAL_LARGE5_REQUIRED_TEXT_FIELDS:
        if field not in text:
            raise ConfigError(f"text_config.{field} is missing")

    linear_and_full_layers(text)
    ffn_types = text.get("ffn_layer_types")
    num_layers = text.get("num_hidden_layers")
    if not isinstance(ffn_types, list) or len(ffn_types) != num_layers:
        raise ConfigError(
            f"text_config.ffn_layer_types length ({len(ffn_types) if isinstance(ffn_types, list) else 'invalid'}) "
            f"disagrees with num_hidden_layers ({num_layers})"
        )
    invalid_ffn = [t for t in ffn_types if t not in ("moe", "dense", "none")]
    if invalid_ffn:
        raise ConfigError(
            f"text_config.ffn_layer_types contains unsupported entry {invalid_ffn[0]!r}"
        )
    if text.get("tie_word_embeddings") is not False:
        raise ConfigError("mistral_large5 requires text_config.tie_word_embeddings = false")
    if text.get("num_key_value_heads") != 1:
        raise ConfigError("mistral_large5 requires text_config.num_key_value_heads = 1")
    vision = document.get("vision_config")
    if vision is not None:
        if not isinstance(vision, dict):
            raise ConfigError("vision_config must be a JSON object when present")
        if vision.get("model_type") != "pixtral":
            raise ConfigError(
                f"vision_config.model_type is {vision.get('model_type')!r}; expected 'pixtral'"
            )


def runtime_files_for_config(config: dict) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return `(required, optional)` runtime files for a `mistral_large5` checkpoint."""
    del config
    return MISTRAL_LARGE5_REQUIRED_RUNTIME_FILES, MISTRAL_LARGE5_OPTIONAL_RUNTIME_FILES


def runtime_files_for_source(
    config: dict, source: Path
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return `(required, optional)` runtime files for a `mistral_large5` source or output dir."""
    del config
    if (source / "config.json").is_file():
        return ("config.json",), tuple(
            f for f in MISTRAL_LARGE5_OPTIONAL_RUNTIME_FILES if f != "config.json"
        )
    return MISTRAL_LARGE5_REQUIRED_RUNTIME_FILES, MISTRAL_LARGE5_OPTIONAL_RUNTIME_FILES


# ---------------------------------------------------------------------------
# Upstream `qscale_weight` block-32 FP8 E4M3FN rounding (pure stdlib + optional numpy)
# ---------------------------------------------------------------------------


def apply_fp8_qscale_rounding_bf16(
    bf16_payload: bytes | bytearray | memoryview,
    qscale_f32_payload: bytes | bytearray | memoryview,
    shape: tuple[int, int],
    *,
    block_size: int = QSCALE_FP8_BLOCK_SIZE,
    backend: str = "auto",
) -> bytes:
    """Apply upstream block-32 FP8 E4M3FN rounding to a 2D `BF16` weight block.

    Each block of `block_size` (32) contiguous elements along the input axis is
    divided by its `F32` `qscale_weight` scalar, rounded to OCP FP8 E4M3FN,
    rescaled back to `F32`, and rounded to `BF16` (RNE).
    """
    rows, cols = shape
    if rows < 0 or cols <= 0 or cols % block_size != 0:
        raise MistralLarge5ConvertError(
            f"qscale FP8 rounding requires shape [rows, cols] with cols divisible by "
            f"{block_size}, got {list(shape)}"
        )
    expected_bf16 = rows * cols * BF16_ITEM_BYTES
    if len(bf16_payload) != expected_bf16:
        raise MistralLarge5ConvertError(
            f"BF16 payload has {len(bf16_payload)} bytes, expected {expected_bf16}"
        )
    n_blocks = cols // block_size
    expected_qscale = rows * n_blocks * 4
    if len(qscale_f32_payload) != expected_qscale:
        raise MistralLarge5ConvertError(
            f"qscale_weight payload has {len(qscale_f32_payload)} bytes, "
            f"expected {expected_qscale} for shape {list(shape)} block_size={block_size}"
        )
    if rows == 0:
        return b""

    if backend in ("auto", "numpy"):
        try:
            np = importlib.import_module("numpy")
        except ImportError:
            if backend == "numpy":
                raise
            np = None
        if np is not None:
            u16_arr = np.frombuffer(bf16_payload, dtype=np.uint16).reshape(
                rows, n_blocks, block_size
            )
            scales_arr = np.frombuffer(qscale_f32_payload, dtype=np.float32).reshape(
                rows, n_blocks, 1
            )
            valid = np.isfinite(scales_arr) & (scales_arr > 0.0)
            safe_s = np.where(valid, scales_arr, np.float32(1.0))

            w_f32 = (u16_arr.astype(np.uint32) << np.uint32(16)).view(np.float32)
            with np.errstate(over="ignore", invalid="ignore"):
                scaled = w_f32 / safe_s

            pos_lut = np.asarray(FP8_E4M3_LUT[:127], dtype=np.float32)
            mids = np.asarray(
                [(FP8_E4M3_LUT[i] + FP8_E4M3_LUT[i + 1]) * 0.5 for i in range(126)],
                dtype=np.float32,
            )
            aval = np.abs(scaled)
            idx = np.searchsorted(mids, aval, side="right")
            # Exact midpoint ties round to the even FP8 code (`(code & 1) == 0`).
            tie_mask = (idx > 0) & ((idx & 1) == 1)
            if np.any(tie_mask):
                tie_idx = idx[tie_mask]
                is_exact_tie = aval[tie_mask] == mids[tie_idx - 1]
                if np.any(is_exact_tie):
                    idx[tie_mask] = np.where(is_exact_tie, tie_idx - 1, tie_idx)
            q_mag = pos_lut[np.minimum(idx, 126)]
            q_val = np.where(np.isnan(scaled), np.float32(math.nan), np.copysign(q_mag, scaled))
            rescaled = (q_val * safe_s).astype(np.float32)

            u32 = rescaled.view(np.uint32)
            is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
            lsb = (u32 >> np.uint32(16)) & np.uint32(1)
            rounded_u16 = ((u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype(np.uint16)
            rounded_u16 = np.where(is_nan, np.uint16(0x7FC0), rounded_u16)
            out_arr = np.where(valid, rounded_u16, u16_arr)
            return out_arr.tobytes()

    u16_vals = struct.unpack(f"<{rows * cols}H", bf16_payload)
    scales = struct.unpack(f"<{rows * n_blocks}f", qscale_f32_payload)
    out_u16 = [0] * (rows * cols)
    pack_f32 = struct.Struct("<f").pack
    unpack_f32 = struct.Struct("<f").unpack

    def _round_f32(val: float) -> float:
        try:
            return unpack_f32(pack_f32(val))[0]
        except OverflowError:
            return math.copysign(math.inf, val)

    for r in range(rows):
        row_base = r * cols
        s_row_base = r * n_blocks
        for b in range(n_blocks):
            s = scales[s_row_base + b]
            c0 = row_base + b * block_size
            if not math.isfinite(s) or s <= 0.0:
                for offset in range(block_size):
                    out_u16[c0 + offset] = u16_vals[c0 + offset]
                continue
            for offset in range(block_size):
                w = bf16_u16_to_f32(u16_vals[c0 + offset])
                # IEEE-754 binary64 -> binary32 double-rounding is exact for f32/f32
                # division and multiplication, giving bit-exact parity with numpy float32.
                scaled = _round_f32(w / s)
                q_byte = f32_to_fp8_e4m3(scaled)
                w_rounded = _round_f32(fp8_e4m3_to_f32(q_byte) * s)
                if math.isnan(w_rounded):
                    out_u16[c0 + offset] = 0x7FC0
                else:
                    out_u16[c0 + offset] = f32_to_bf16_u16(w_rounded)
    return struct.pack(f"<{len(out_u16)}H", *out_u16)


def permute_interleaved_to_neox_rows(
    payload: bytes | bytearray | memoryview,
    shape: tuple[int, int],
    *,
    num_heads: int,
    item_bytes: int,
) -> bytes:
    """Permute Megatron interleaved RoPE rows `(2i, 2i+1)` into HF NeoX half-split layout.

    Equivalent to:
        w.reshape(num_heads, head_dim // 2, 2, in_features)
         .transpose(0, 2, 1, 3)
         .reshape(out_features, in_features)
    """
    out_features, in_features = shape
    if num_heads <= 0 or out_features % num_heads != 0:
        raise MistralLarge5ConvertError(
            f"RoPE row permutation requires out_features ({out_features}) divisible by "
            f"num_heads ({num_heads})"
        )
    head_dim = out_features // num_heads
    if head_dim % 2 != 0:
        raise MistralLarge5ConvertError(
            f"RoPE row permutation requires even head_dim, got {head_dim}"
        )
    row_bytes = in_features * item_bytes
    expected = out_features * row_bytes
    if len(payload) != expected:
        raise MistralLarge5ConvertError(
            f"RoPE row permutation payload has {len(payload)} bytes, expected {expected}"
        )
    mv = memoryview(payload)
    out = bytearray(expected)
    half = head_dim // 2
    for h in range(num_heads):
        head_base = h * head_dim
        for j in range(half):
            src_even = (head_base + 2 * j) * row_bytes
            src_odd = (head_base + 2 * j + 1) * row_bytes
            dst_first = (head_base + j) * row_bytes
            dst_second = (head_base + half + j) * row_bytes
            out[dst_first : dst_first + row_bytes] = mv[src_even : src_even + row_bytes]
            out[dst_second : dst_second + row_bytes] = mv[src_odd : src_odd + row_bytes]
    return bytes(out)


# ---------------------------------------------------------------------------
# Megatron 72-sublayer -> 40-layer Canonical HF/MLX Discovery & Folding
# ---------------------------------------------------------------------------

_MEGATRON_EXPERT_RE = re.compile(
    r"^layers\.(\d+)\.(?:feed_forward\.)?experts\.(\d+)\.(w1|w2)\.(weight|weight_scale|qscale_weight|scales)$"
)
_MEGATRON_MTP_EXPERT_RE = re.compile(
    r"^mtp_layers\.(\d+)\.(?:feed_forward\.)?experts\.(\d+)\.(w1|w2)\.(weight|weight_scale|qscale_weight|scales)$"
)
_CANON_SWITCH_RE = re.compile(
    r"^(language_model\.(?:model|mtp)\.layers\.\d+\.mlp\.switch_mlp\.(?:w1|w2))\.(weight|scales)$"
)
_VISION_LAYER_RE = re.compile(r"^vision_encoder\.transformer\.layers\.(\d+)\.(.+)$")

_DTYPE_ITEM_BYTES = {
    "BF16": 2,
    "F16": 2,
    "F32": 4,
    "I64": 8,
    "I32": 4,
    "U32": 4,
    "U8": 1,
}


def _row_bytes(dtype: str, shape: tuple[int, ...]) -> int:
    item = _DTYPE_ITEM_BYTES.get(dtype)
    if item is None:
        raise MistralLarge5ConvertError(f"unsupported tensor dtype '{dtype}'")
    if len(shape) <= 1:
        elems = shape[0] if shape else 1
        return elems * item
    inner = 1
    for dim in shape[1:]:
        inner *= dim
    return inner * item


def _make_whole_segment(
    source: Path, shard_name: str, header: SourceHeader, entry: HeaderEntry
) -> RowSliceSegment:
    row_count = entry.shape[0] if entry.shape else 1
    rb = _row_bytes(entry.dtype, entry.shape)
    return RowSliceSegment(
        shard_name=shard_name,
        shard_path=source / shard_name,
        header=header,
        entry=entry,
        byte_offset=0,
        row_count=row_count,
        row_bytes=rb,
    )


def _make_virtual(
    name: str,
    source: Path,
    shard_name: str,
    header: SourceHeader,
    entry: HeaderEntry,
    *,
    transpose_conv1d: bool = False,
    qscale_segment: RowSliceSegment | None = None,
    permute_rope_heads: int | None = None,
) -> VirtualTensorSpec:
    seg = _make_whole_segment(source, shard_name, header, entry)
    shape = entry.shape
    eff_transpose = False
    if transpose_conv1d:
        if len(shape) == 3 and shape[1] == 1:
            shape = (shape[0], shape[2], 1)
            eff_transpose = True
        elif len(shape) == 2:
            # 2D `[C, K]` -> MLX 3D `[C, K, 1]` has identical row-major bytes.
            shape = (shape[0], shape[1], 1)
            eff_transpose = False
    return VirtualTensorSpec(
        name=name,
        dtype=entry.dtype,
        shape=shape,
        nbytes=entry.nbytes,
        host_shard=shard_name,
        segments=(seg,),
        transpose_conv1d=eff_transpose,
        qscale_segment=qscale_segment,
        permute_rope_heads=permute_rope_heads,
    )


def _make_concat_virtual(
    name: str,
    parts: list[tuple[str, SourceHeader, HeaderEntry]],
    source: Path,
    *,
    transpose_conv1d: bool = False,
    qscale_parts: list[RowSliceSegment | None] | None = None,
    error_cls: type[Exception] = MistralLarge5ConvertError,
) -> VirtualTensorSpec:
    first_shard, _, first_entry = parts[0]
    dtype = first_entry.dtype
    tail_shape = first_entry.shape[1:]
    total_rows = 0
    total_nbytes = 0
    segments: list[RowSliceSegment] = []
    for shard_name, header, entry in parts:
        if entry.dtype != dtype:
            raise error_cls(
                f"'{name}': concatenated source '{entry.name}' has dtype '{entry.dtype}', "
                f"expected '{dtype}'"
            )
        if entry.shape[1:] != tail_shape:
            raise error_cls(
                f"'{name}': concatenated source '{entry.name}' has trailing shape "
                f"{list(entry.shape[1:])}, expected {list(tail_shape)}"
            )
        total_rows += entry.shape[0]
        total_nbytes += entry.nbytes
        segments.append(_make_whole_segment(source, shard_name, header, entry))

    shape: tuple[int, ...] = (total_rows, *tail_shape)
    eff_transpose = False
    if transpose_conv1d:
        if len(shape) == 3 and shape[1] == 1:
            shape = (shape[0], shape[2], 1)
            eff_transpose = True
        elif len(shape) == 2:
            # 2D `[C, K]` -> MLX 3D `[C, K, 1]` has identical row-major bytes.
            shape = (shape[0], shape[1], 1)
            eff_transpose = False

    has_any_qscale = bool(qscale_parts) and any(q is not None for q in qscale_parts)
    return VirtualTensorSpec(
        name=name,
        dtype=dtype,
        shape=shape,
        nbytes=total_nbytes,
        host_shard=first_shard,
        segments=tuple(segments),
        transpose_conv1d=eff_transpose,
        qscale_segments=tuple(qscale_parts) if has_any_qscale and qscale_parts is not None else (),
    )


def _qscale_key_for(weight_key: str, weight_map: dict[str, str]) -> str | None:
    if not weight_key.endswith(".weight"):
        return None
    cand = weight_key[: -len(".weight")] + ".qscale_weight"
    return cand if cand in weight_map else None


def _map_vision_key(raw_key: str) -> str | None:
    """Map Megatron `vision_encoder.*` / `patch_merger.*` / `vision_language_adapter.*` to HF/MLX names."""
    if raw_key == "vision_encoder.patch_conv.weight":
        return "vision_tower.patch_conv.weight"
    if raw_key == "vision_encoder.ln_pre.weight":
        return "vision_tower.ln_pre.weight"
    if raw_key in ("pre_mm_projector_norm.weight", "vision_language_adapter.norm.weight"):
        return "multi_modal_projector.norm.weight"
    if raw_key == "patch_merger.merging_layer.weight":
        return "multi_modal_projector.patch_merger.merging_layer.weight"
    if raw_key == "vision_language_adapter.w_in.weight":
        return "multi_modal_projector.linear_1.weight"
    if raw_key == "vision_language_adapter.w_out.weight":
        return "multi_modal_projector.linear_2.weight"
    m = _VISION_LAYER_RE.match(raw_key)
    if m is None:
        return None
    layer_idx, suffix = m.group(1), m.group(2)
    proj_map = {
        "attention.wq.weight": "attention.q_proj.weight",
        "attention.wk.weight": "attention.k_proj.weight",
        "attention.wv.weight": "attention.v_proj.weight",
        "attention.wo.weight": "attention.o_proj.weight",
        "feed_forward.w1.weight": "feed_forward.gate_proj.weight",
        "feed_forward.w3.weight": "feed_forward.up_proj.weight",
        "feed_forward.w2.weight": "feed_forward.down_proj.weight",
    }
    mapped = proj_map.get(suffix, suffix)
    return f"vision_tower.transformer.layers.{layer_idx}.{mapped}"


def _build_mxfp4_spec_from_experts(
    canonical_base: str,
    by_eid: dict[int, tuple[tuple[str, SourceHeader, HeaderEntry], tuple[str, SourceHeader, HeaderEntry]]],
    expected_experts: int,
    source: Path,
    *,
    error_cls: type[Exception] = MistralLarge5ConvertError,
) -> Mxfp4PassthroughSpec:
    missing = [e for e in range(expected_experts) if e not in by_eid]
    if missing:
        raise error_cls(
            f"'{canonical_base}': missing expert {missing[0]} (expected 0..{expected_experts - 1})"
        )
    extra = [e for e in by_eid if e < 0 or e >= expected_experts]
    if extra:
        raise error_cls(
            f"'{canonical_base}': unexpected expert {extra[0]} (n_routed_experts={expected_experts})"
        )

    w_segments: list[RowSliceSegment] = []
    s_segments: list[RowSliceSegment] = []
    common_w_shape: tuple[int, int] | None = None
    common_s_shape: tuple[int, int] | None = None
    total_w_bytes = 0
    total_s_bytes = 0
    host_shard = by_eid[0][0][0]

    for eid in range(expected_experts):
        (w_shard, w_hdr, w_entry), (s_shard, s_hdr, s_entry) = by_eid[eid]
        if w_entry.dtype != "U8" or len(w_entry.shape) != 2:
            raise error_cls(
                f"'{w_entry.name}': expected 2D U8 MXFP4 expert weight, got "
                f"{w_entry.dtype} {list(w_entry.shape)}"
            )
        if s_entry.dtype != "U8" or len(s_entry.shape) != 2:
            raise error_cls(
                f"'{s_entry.name}': expected 2D U8 MXFP4 expert scales, got "
                f"{s_entry.dtype} {list(s_entry.shape)}"
            )
        out_f, in_packed = w_entry.shape
        if in_packed % 16 != 0:
            raise error_cls(
                f"'{w_entry.name}': MXFP4 packed width {in_packed} must be divisible by 16"
            )
        in_features = in_packed * 2
        expected_s_shape = (out_f, in_features // MXFP4_GROUP_SIZE)
        if s_entry.shape != expected_s_shape:
            raise error_cls(
                f"'{s_entry.name}': scale shape {list(s_entry.shape)} disagrees with "
                f"expected {list(expected_s_shape)} for weight shape {list(w_entry.shape)}"
            )
        if common_w_shape is None:
            common_w_shape = (out_f, in_packed)
            common_s_shape = expected_s_shape
        elif (out_f, in_packed) != common_w_shape:
            raise error_cls(
                f"'{w_entry.name}': shape {list(w_entry.shape)} disagrees with expert 0 "
                f"shape {list(common_w_shape)}"
            )
        w_segments.append(_make_whole_segment(source, w_shard, w_hdr, w_entry))
        s_segments.append(_make_whole_segment(source, s_shard, s_hdr, s_entry))
        total_w_bytes += w_entry.nbytes
        total_s_bytes += s_entry.nbytes

    assert common_w_shape is not None and common_s_shape is not None
    out_f, in_packed = common_w_shape
    in_features = in_packed * 2
    return Mxfp4PassthroughSpec(
        weight_key=f"{canonical_base}.weight",
        scales_key=f"{canonical_base}.scales",
        shape_u32=(expected_experts, out_f, in_features // 8),
        scales_shape=(expected_experts, common_s_shape[0], common_s_shape[1]),
        weight_nbytes=total_w_bytes,
        scales_nbytes=total_s_bytes,
        host_shard=host_shard,
        weight_segments=tuple(w_segments),
        scale_segments=tuple(s_segments),
    )


def _discover_canonical_sources(
    source: Path,
    weight_map: dict[str, str],
    headers: dict[str, SourceHeader],
    config: dict,
    *,
    error_cls: type[Exception] = MistralLarge5ConvertError,
) -> DiscoveredSources:
    """Discover sources from an already-canonical HF/MLX `mistral_large5` checkpoint."""
    del config
    virtuals: dict[str, VirtualTensorSpec] = {}
    mxfp4_specs: dict[str, Mxfp4PassthroughSpec] = {}
    consumed: set[str] = set()

    # Detect already-stacked MXFP4 switch_mlp weights (`U32` or `U8` + `U8` scales).
    switch_bases: set[str] = set()
    for key in weight_map:
        m = _CANON_SWITCH_RE.match(key)
        if m is not None:
            switch_bases.add(m.group(1))

    for base in sorted(switch_bases):
        w_key = f"{base}.weight"
        s_key = f"{base}.scales"
        if w_key in weight_map and s_key in weight_map:
            w_shard = weight_map[w_key]
            s_shard = weight_map[s_key]
            w_entry = headers[w_shard].entry(w_key)
            s_entry = headers[s_shard].entry(s_key)
            if w_entry.dtype in ("U32", "U8") and s_entry.dtype == "U8" and len(w_entry.shape) == 3:
                e_count, out_f, w_cols = w_entry.shape
                in_features = w_cols * 8 if w_entry.dtype == "U32" else w_cols * 2
                if in_features % MXFP4_GROUP_SIZE != 0 or in_features % 8 != 0:
                    raise error_cls(
                        f"'{w_key}': MXFP4 unpacked width {in_features} must be divisible by 32"
                    )
                expected_s = (e_count, out_f, in_features // MXFP4_GROUP_SIZE)
                if s_entry.shape != expected_s:
                    raise error_cls(
                        f"'{s_key}': shape {list(s_entry.shape)} disagrees with expected {list(expected_s)}"
                    )
                mxfp4_specs[w_key] = Mxfp4PassthroughSpec(
                    weight_key=w_key,
                    scales_key=s_key,
                    shape_u32=(e_count, out_f, in_features // 8),
                    scales_shape=s_entry.shape,
                    weight_nbytes=w_entry.nbytes,
                    scales_nbytes=s_entry.nbytes,
                    host_shard=w_shard,
                    weight_segments=(_make_whole_segment(source, w_shard, headers[w_shard], w_entry),),
                    scale_segments=(_make_whole_segment(source, s_shard, headers[s_shard], s_entry),),
                )
                consumed.add(w_key)
                consumed.add(s_key)

    for key, shard_name in sorted(weight_map.items()):
        if key in consumed or key.endswith(".qscale_weight") or key.endswith(".qscale_act"):
            continue
        entry = headers[shard_name].entry(key)
        qscale_k = _qscale_key_for(key, weight_map)
        qseg = None
        if qscale_k is not None:
            qs_shard = weight_map[qscale_k]
            qseg = _make_whole_segment(
                source, qs_shard, headers[qs_shard], headers[qs_shard].entry(qscale_k)
            )
        is_conv = key.endswith(".conv1d.weight") and len(entry.shape) == 3 and entry.shape[1] == 1
        virtuals[key] = _make_virtual(
            key,
            source,
            shard_name,
            headers[shard_name],
            entry,
            transpose_conv1d=is_conv,
            qscale_segment=qseg,
        )

    return DiscoveredSources(
        virtual_tensors=virtuals,
        mxfp4_passthrough=mxfp4_specs,
    )


def discover_mistral_large5_sources(
    source: Path,
    weight_map: dict[str, str],
    headers: dict[str, SourceHeader],
    config: dict,
    *,
    error_cls: type[Exception] = MistralLarge5ConvertError,
) -> DiscoveredSources:
    """Fold Megatron 72-sublayer `mistral_large5` sources into 40-layer canonical HF/MLX layout."""
    # If checkpoint is already in canonical `language_model.model.*` layout, handle directly.
    if any(k.startswith("language_model.model.") for k in weight_map):
        return _discover_canonical_sources(
            source, weight_map, headers, config, error_cls=error_cls
        )

    text = text_config_of(config)
    pattern = text.get("hybrid_layer_pattern")
    if not isinstance(pattern, str) or not pattern:
        raise error_cls(
            "Megatron mistral_large5 source requires text_config.hybrid_layer_pattern"
        )
    folded_layers, _, _ = parse_hybrid_layer_pattern(pattern)
    n_experts = int(text["n_routed_experts"])

    virtuals: dict[str, VirtualTensorSpec] = {}
    mxfp4_specs: dict[str, Mxfp4PassthroughSpec] = {}
    used_raw: set[str] = set()

    def _get(raw_key: str) -> tuple[str, SourceHeader, HeaderEntry] | None:
        shard_name = weight_map.get(raw_key)
        if shard_name is None:
            return None
        used_raw.add(raw_key)
        return shard_name, headers[shard_name], headers[shard_name].entry(raw_key)

    def _qseg_for(raw_key: str) -> RowSliceSegment | None:
        qk = _qscale_key_for(raw_key, weight_map)
        if qk is None:
            return None
        used_raw.add(qk)
        qs_shard = weight_map[qk]
        return _make_whole_segment(
            source, qs_shard, headers[qs_shard], headers[qs_shard].entry(qk)
        )

    def _map_one(
        raw_key: str,
        canon_key: str,
        *,
        transpose_conv1d: bool = False,
        permute_rope_heads: int | None = None,
    ) -> bool:
        found = _get(raw_key)
        if found is None:
            return False
        shard_name, header, entry = found
        virtuals[canon_key] = _make_virtual(
            canon_key,
            source,
            shard_name,
            header,
            entry,
            transpose_conv1d=transpose_conv1d,
            qscale_segment=_qseg_for(raw_key),
            permute_rope_heads=permute_rope_heads,
        )
        return True

    def _map_first(
        raw_keys: Sequence[str],
        canon_key: str,
        *,
        transpose_conv1d: bool = False,
    ) -> bool:
        for rk in raw_keys:
            if _map_one(rk, canon_key, transpose_conv1d=transpose_conv1d):
                return True
        return False

    def _map_concat(
        raw_keys: Sequence[str], canon_key: str, *, transpose_conv1d: bool = False
    ) -> bool:
        snapshot = set(used_raw)
        parts: list[tuple[str, SourceHeader, HeaderEntry]] = []
        qparts: list[RowSliceSegment | None] = []
        for rk in raw_keys:
            found = _get(rk)
            if found is None:
                used_raw.clear()
                used_raw.update(snapshot)
                return False
            parts.append(found)
            qparts.append(_qseg_for(rk))
        virtuals[canon_key] = _make_concat_virtual(
            canon_key,
            parts,
            source,
            transpose_conv1d=transpose_conv1d,
            qscale_parts=qparts,
            error_cls=error_cls,
        )
        return True

    # 1. Top-level text trunk embeddings / readout / norm / lm_head.
    _map_one("tok_embeddings.weight", "language_model.model.embed_tokens.weight")
    _map_one("output.weight", "language_model.lm_head.weight")
    _map_one("norm.weight", "language_model.model.norm.weight")
    _map_one(
        "wide_residual_readout.read_logit",
        "language_model.model.wide_residual_readout.read_logit",
    )

    # 2. Index per-expert MXFP4 weights & scales for trunk and MTP layers.
    trunk_experts: dict[tuple[int, str], dict[int, dict[str, tuple[str, SourceHeader, HeaderEntry]]]] = {}
    mtp_experts: dict[tuple[int, str], dict[int, dict[str, tuple[str, SourceHeader, HeaderEntry]]]] = {}
    for raw_key, shard_name in weight_map.items():
        m_trunk = _MEGATRON_EXPERT_RE.match(raw_key)
        if m_trunk is not None:
            sub_idx, eid, proj, kind = (
                int(m_trunk.group(1)),
                int(m_trunk.group(2)),
                m_trunk.group(3),
                m_trunk.group(4),
            )
            trunk_experts.setdefault((sub_idx, proj), {}).setdefault(eid, {})[kind] = (
                shard_name,
                headers[shard_name],
                headers[shard_name].entry(raw_key),
            )
            used_raw.add(raw_key)
            continue
        m_mtp = _MEGATRON_MTP_EXPERT_RE.match(raw_key)
        if m_mtp is not None:
            m_idx, eid, proj, kind = (
                int(m_mtp.group(1)),
                int(m_mtp.group(2)),
                m_mtp.group(3),
                m_mtp.group(4),
            )
            mtp_experts.setdefault((m_idx, proj), {}).setdefault(eid, {})[kind] = (
                shard_name,
                headers[shard_name],
                headers[shard_name].entry(raw_key),
            )
            used_raw.add(raw_key)

    def _emit_expert_bank(
        canon_base: str,
        by_eid_raw: dict[int, dict[str, tuple[str, SourceHeader, HeaderEntry]]],
    ) -> None:
        paired: dict[
            int,
            tuple[tuple[str, SourceHeader, HeaderEntry], tuple[str, SourceHeader, HeaderEntry]],
        ] = {}
        for eid, kinds in by_eid_raw.items():
            w_tup = kinds.get("weight")
            s_tup = (
                kinds.get("weight_scale")
                or kinds.get("scales")
                or kinds.get("qscale_weight")
            )
            if w_tup is None or s_tup is None:
                raise error_cls(
                    f"'{canon_base}' expert {eid}: missing MXFP4 weight or scale companion"
                )
            paired[eid] = (w_tup, s_tup)
        spec = _build_mxfp4_spec_from_experts(
            canon_base, paired, n_experts, source, error_cls=error_cls
        )
        mxfp4_specs[spec.weight_key] = spec

    # 3. Fold 72 Megatron sublayers -> 40 canonical layers.
    for spec in folded_layers:
        a_sub = f"layers.{spec.attn_sublayer}"
        c_base = f"language_model.model.layers.{spec.layer_idx}"
        c_attn = f"{c_base}.self_attn"
        c_ares = f"{c_base}.attention_wide_residual"

        # Attention wide residual & input norm
        _map_first(
            (f"{a_sub}.attention_connection.reader.read_logit", f"{a_sub}.reader.read_logit"),
            f"{c_ares}.read_logit",
        )
        _map_first(
            (f"{a_sub}.attention_connection.writer.write_logit", f"{a_sub}.writer.write_logit"),
            f"{c_ares}.write_logit",
        )
        _map_first(
            (
                f"{a_sub}.attention_connection.writer.discount.retention_logit",
                f"{a_sub}.writer.discount.retention_logit",
            ),
            f"{c_ares}.retention_logit",
        )
        _map_one(f"{a_sub}.attention_norm.weight", f"{c_base}.input_layernorm.weight")

        if spec.attn_type == "linear_attention":
            # GDP linear attention: fused wqkv_gate or separate wq/wk/wv/wo_gate
            if not _map_one(
                f"{a_sub}.attention.wqkv_gate.weight", f"{c_attn}.wqkv_gate.weight"
            ):
                _map_concat(
                    (
                        f"{a_sub}.attention.wq.weight",
                        f"{a_sub}.attention.wk.weight",
                        f"{a_sub}.attention.wv.weight",
                        f"{a_sub}.attention.wo_gate.weight",
                    ),
                    f"{c_attn}.wqkv_gate.weight",
                )
            if not _map_one(
                f"{a_sub}.attention.w_decay_beta.weight",
                f"{c_attn}.w_decay_beta.weight",
            ):
                _map_concat(
                    (
                        f"{a_sub}.attention.w_decay.weight",
                        f"{a_sub}.attention.w_beta.weight",
                    ),
                    f"{c_attn}.w_decay_beta.weight",
                )
            # Separate Q/K/V depthwise conv1d (2D [C, K] or 3D [C, 1, K]) -> MLX [C, K, 1]
            if not _map_one(
                f"{a_sub}.attention.conv1d.weight",
                f"{c_attn}.conv1d.weight",
                transpose_conv1d=True,
            ):
                _map_concat(
                    (
                        f"{a_sub}.attention.q_conv1d.weight",
                        f"{a_sub}.attention.k_conv1d.weight",
                        f"{a_sub}.attention.v_conv1d.weight",
                    ),
                    f"{c_attn}.conv1d.weight",
                    transpose_conv1d=True,
                )
            _map_first(
                (f"{a_sub}.attention.decay.A_log", f"{a_sub}.attention.A_log"),
                f"{c_attn}.A_log",
            )
            _map_first(
                (f"{a_sub}.attention.decay.dt_bias", f"{a_sub}.attention.dt_bias"),
                f"{c_attn}.dt_bias",
            )
            _map_one(f"{a_sub}.attention.o_norm.weight", f"{c_attn}.o_norm.weight")
            _map_one(f"{a_sub}.attention.wo.weight", f"{c_attn}.o_proj.weight")
        else:
            # Sparse-MQA full attention + DSA indexer
            if not _map_one(
                f"{a_sub}.attention.qkv_proj.weight", f"{c_attn}.qkv_proj.weight"
            ):
                _map_concat(
                    (
                        f"{a_sub}.attention.wq.weight",
                        f"{a_sub}.attention.wk.weight",
                        f"{a_sub}.attention.wv.weight",
                    ),
                    f"{c_attn}.qkv_proj.weight",
                )
            _map_one(f"{a_sub}.attention.wo.weight", f"{c_attn}.o_proj.weight")
            for src_idx, dst_idx in (
                ("indexer.wq_b.weight", "indexer.wq_b.weight"),
                ("indexer.wk.weight", "indexer.wk.weight"),
                ("indexer.weights_proj.weight", "indexer.weights_proj.weight"),
                ("indexer.q_input_norm.weight", "indexer.q_input_norm.weight"),
                ("indexer.q_input_norm.bias", "indexer.q_input_norm.bias"),
                ("indexer.k_norm.weight", "indexer.k_norm.weight"),
                ("indexer.k_norm.bias", "indexer.k_norm.bias"),
            ):
                _map_one(f"{a_sub}.attention.{src_idx}", f"{c_attn}.{dst_idx}")

        # FFN sublayer (dense at ffn_sublayer, or LatentMoE merged onto attn_sublayer with fallback to ffn_sublayer)
        if spec.ffn_sublayer is not None:
            c_mlp = f"{c_base}.mlp"
            c_fres = f"{c_base}.ffn_wide_residual"
            if spec.ffn_type == "dense":
                f_sub = f"layers.{spec.ffn_sublayer}"
                _map_first(
                    (f"{f_sub}.ffn_connection.reader.read_logit", f"{f_sub}.reader.read_logit"),
                    f"{c_fres}.read_logit",
                )
                _map_first(
                    (f"{f_sub}.ffn_connection.writer.write_logit", f"{f_sub}.writer.write_logit"),
                    f"{c_fres}.write_logit",
                )
                _map_first(
                    (
                        f"{f_sub}.ffn_connection.writer.discount.retention_logit",
                        f"{f_sub}.writer.discount.retention_logit",
                    ),
                    f"{c_fres}.retention_logit",
                )
                _map_one(
                    f"{f_sub}.ffn_norm.weight", f"{c_base}.post_attention_layernorm.weight"
                )
                _map_first(
                    (f"{f_sub}.ffn.ffn.w1.weight", f"{f_sub}.feed_forward.w1.weight"),
                    f"{c_mlp}.w1.weight",
                )
                _map_first(
                    (f"{f_sub}.ffn.ffn.w2.weight", f"{f_sub}.feed_forward.w2.weight"),
                    f"{c_mlp}.w2.weight",
                )
            elif spec.ffn_type == "moe":
                moe_on_attn = (
                    f"{a_sub}.gate.weight" in weight_map
                    or f"{a_sub}.ffn_norm.weight" in weight_map
                    or (spec.attn_sublayer, "w1") in trunk_experts
                )
                m_sub_idx = spec.attn_sublayer if moe_on_attn else spec.ffn_sublayer
                m_sub = f"layers.{m_sub_idx}"

                _map_first(
                    (f"{m_sub}.ffn_connection.reader.read_logit", f"{m_sub}.reader.read_logit"),
                    f"{c_fres}.read_logit",
                )
                _map_first(
                    (f"{m_sub}.ffn_connection.writer.write_logit", f"{m_sub}.writer.write_logit"),
                    f"{c_fres}.write_logit",
                )
                _map_first(
                    (
                        f"{m_sub}.ffn_connection.writer.discount.retention_logit",
                        f"{m_sub}.writer.discount.retention_logit",
                    ),
                    f"{c_fres}.retention_logit",
                )
                _map_one(
                    f"{m_sub}.ffn_norm.weight", f"{c_base}.post_attention_layernorm.weight"
                )
                _map_first(
                    (
                        f"{m_sub}.shortcut_moe_reader.read_logit",
                        f"{m_sub}.shortcut_reader.read_logit",
                    ),
                    f"{c_mlp}.shortcut_wide_residual.read_logit",
                )
                _map_first(
                    (
                        f"{m_sub}.shortcut_moe_pre_norm.weight",
                        f"{m_sub}.shortcut_norm.weight",
                    ),
                    f"{c_mlp}.shortcut_norm.weight",
                )
                _map_first(
                    (f"{m_sub}.gate.weight", f"{m_sub}.feed_forward.gate.weight"),
                    f"{c_mlp}.gate.weight",
                )
                _map_first(
                    (
                        f"{m_sub}.router_biases",
                        f"{m_sub}.feed_forward.router_biases",
                        f"{m_sub}.feed_forward.gate.bias",
                    ),
                    f"{c_mlp}.router_biases",
                )
                _map_first(
                    (
                        f"{m_sub}.routed_expert_down_proj.weight",
                        f"{m_sub}.feed_forward.routed_expert_down_proj.weight",
                    ),
                    f"{c_mlp}.routed_expert_down_proj.weight",
                )
                _map_first(
                    (
                        f"{m_sub}.routed_expert_norm.weight",
                        f"{m_sub}.feed_forward.routed_expert_norm.weight",
                    ),
                    f"{c_mlp}.routed_expert_norm.weight",
                )
                _map_first(
                    (
                        f"{m_sub}.routed_expert_up_proj.weight",
                        f"{m_sub}.feed_forward.routed_expert_up_proj.weight",
                    ),
                    f"{c_mlp}.routed_expert_up_proj.weight",
                )
                _map_first(
                    (
                        f"{m_sub}.shared_experts.w1.weight",
                        f"{m_sub}.feed_forward.shared_experts.w1.weight",
                    ),
                    f"{c_mlp}.shared_experts.w1.weight",
                )
                _map_first(
                    (
                        f"{m_sub}.shared_experts.w2.weight",
                        f"{m_sub}.feed_forward.shared_experts.w2.weight",
                    ),
                    f"{c_mlp}.shared_experts.w2.weight",
                )
                for proj in ("w1", "w2"):
                    by_eid_raw = trunk_experts.get((m_sub_idx, proj))
                    if by_eid_raw:
                        _emit_expert_bank(
                            f"{c_mlp}.switch_mlp.{proj}", by_eid_raw
                        )

    # 4. Native MTP (`mtp_*` and `mtp_layers.0.*` -> `language_model.mtp.*`).
    _map_first(
        ("mtp_linear.weight", "mtp_layers.0.eagle_linear.weight"),
        "language_model.mtp.eagle_linear.weight",
    )
    _map_first(
        ("mtp_norm_e.weight", "mtp_layers.0.norm_e.weight"),
        "language_model.mtp.norm_e.weight",
    )
    _map_first(
        ("mtp_norm_h.weight", "mtp_layers.0.norm_h.weight"),
        "language_model.mtp.norm_h.weight",
    )
    _map_first(
        ("mtp_norm.weight", "mtp_layers.0.norm.weight"),
        "language_model.mtp.norm.weight",
    )
    mtp_base = "language_model.mtp.layers.0"
    _map_one("mtp_layers.0.attention_norm.weight", f"{mtp_base}.input_layernorm.weight")
    _map_one("mtp_layers.0.ffn_norm.weight", f"{mtp_base}.post_attention_layernorm.weight")
    if not _map_one(
        "mtp_layers.0.attention.qkv_proj.weight", f"{mtp_base}.self_attn.qkv_proj.weight"
    ):
        _map_concat(
            (
                "mtp_layers.0.attention.wq.weight",
                "mtp_layers.0.attention.wk.weight",
                "mtp_layers.0.attention.wv.weight",
            ),
            f"{mtp_base}.self_attn.qkv_proj.weight",
        )
    _map_one("mtp_layers.0.attention.wo.weight", f"{mtp_base}.self_attn.o_proj.weight")
    for src_idx, dst_idx in (
        ("indexer.wq_b.weight", "indexer.wq_b.weight"),
        ("indexer.wk.weight", "indexer.wk.weight"),
        ("indexer.weights_proj.weight", "indexer.weights_proj.weight"),
        ("indexer.q_input_norm.weight", "indexer.q_input_norm.weight"),
        ("indexer.q_input_norm.bias", "indexer.q_input_norm.bias"),
        ("indexer.k_norm.weight", "indexer.k_norm.weight"),
        ("indexer.k_norm.bias", "indexer.k_norm.bias"),
    ):
        _map_one(f"mtp_layers.0.attention.{src_idx}", f"{mtp_base}.self_attn.{dst_idx}")
    _map_first(
        ("mtp_layers.0.shortcut_moe_pre_norm.weight", "mtp_layers.0.shortcut_norm.weight"),
        f"{mtp_base}.mlp.shortcut_norm.weight",
    )
    _map_first(
        ("mtp_layers.0.gate.weight", "mtp_layers.0.feed_forward.gate.weight"),
        f"{mtp_base}.mlp.gate.weight",
    )
    _map_first(
        (
            "mtp_layers.0.router_biases",
            "mtp_layers.0.feed_forward.router_biases",
            "mtp_layers.0.feed_forward.gate.bias",
        ),
        f"{mtp_base}.mlp.router_biases",
    )
    _map_first(
        (
            "mtp_layers.0.routed_expert_down_proj.weight",
            "mtp_layers.0.feed_forward.routed_expert_down_proj.weight",
        ),
        f"{mtp_base}.mlp.routed_expert_down_proj.weight",
    )
    _map_first(
        (
            "mtp_layers.0.routed_expert_norm.weight",
            "mtp_layers.0.feed_forward.routed_expert_norm.weight",
        ),
        f"{mtp_base}.mlp.routed_expert_norm.weight",
    )
    _map_first(
        (
            "mtp_layers.0.routed_expert_up_proj.weight",
            "mtp_layers.0.feed_forward.routed_expert_up_proj.weight",
        ),
        f"{mtp_base}.mlp.routed_expert_up_proj.weight",
    )
    _map_first(
        (
            "mtp_layers.0.shared_experts.w1.weight",
            "mtp_layers.0.feed_forward.shared_experts.w1.weight",
        ),
        f"{mtp_base}.mlp.shared_experts.w1.weight",
    )
    _map_first(
        (
            "mtp_layers.0.shared_experts.w2.weight",
            "mtp_layers.0.feed_forward.shared_experts.w2.weight",
        ),
        f"{mtp_base}.mlp.shared_experts.w2.weight",
    )
    for proj in ("w1", "w2"):
        by_eid_raw = mtp_experts.get((0, proj))
        if by_eid_raw:
            _emit_expert_bank(f"{mtp_base}.mlp.switch_mlp.{proj}", by_eid_raw)

    # 5. Pixtral vision encoder & multimodal projector (with Megatron interleaved -> HF NeoX RoPE permutation on wq/wk).
    vision_cfg = config.get("vision_config") if isinstance(config.get("vision_config"), dict) else {}
    vision_num_heads = int(vision_cfg.get("num_attention_heads", 16))
    for raw_key in sorted(weight_map):
        if raw_key in used_raw or raw_key.endswith(".qscale_weight") or raw_key.endswith(".qscale_act"):
            continue
        mapped_vis = _map_vision_key(raw_key)
        if mapped_vis is not None:
            needs_rope_perm = raw_key.endswith(
                (".attention.wq.weight", ".attention.wk.weight")
            )
            _map_one(
                raw_key,
                mapped_vis,
                permute_rope_heads=vision_num_heads if needs_rope_perm else None,
            )

    # 6. Fail-closed check: ensure zero Megatron tensors (including orphan
    # `.qscale_weight` scales; `.qscale_act` is intentionally unused for
    # dynamic activations) were silently dropped.
    unmapped = sorted(
        k
        for k in weight_map
        if k not in used_raw and not k.endswith(".qscale_act")
    )
    if unmapped:
        raise error_cls(
            f"unmapped Megatron mistral_large5 source tensor(s) ({len(unmapped)}): "
            f"{unmapped[0]!r}"
        )

    return DiscoveredSources(
        virtual_tensors=virtuals,
        mxfp4_passthrough=mxfp4_specs,
    )


# ---------------------------------------------------------------------------
# Portable Tekken (`tekken.json`) -> HF `tokenizer.json` + `chat_template.jinja`
# ---------------------------------------------------------------------------


def _bytes_to_unicode() -> dict[int, str]:
    """GPT-2 / Hugging Face `ByteLevel` bijective byte-to-unicode table."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def _reconstruct_tekken_bpe_merges(
    entries: list[tuple[bytes, int]], byte_to_char: dict[int, str]
) -> list[list[str]]:
    """Reconstruct ordered BPE merge pairs from Tekken byte-level ranks."""
    bytes_to_rank = {raw: rank for raw, rank in entries}
    single_bytes = tuple(bytes([b]) for b in range(256))
    bl_cache: dict[bytes, str] = {}

    def _to_bl(raw: bytes) -> str:
        cached = bl_cache.get(raw)
        if cached is not None:
            return cached
        rendered = "".join(byte_to_char[b] for b in raw)
        bl_cache[raw] = rendered
        return rendered

    merges: list[list[str]] = []
    for raw, _rank in entries:
        length = len(raw)
        if length < 2:
            continue
        if length == 2:
            if single_bytes[raw[0]] in bytes_to_rank and single_bytes[raw[1]] in bytes_to_rank:
                merges.append([byte_to_char[raw[0]], byte_to_char[raw[1]]])
            continue

        parts = [single_bytes[b] for b in raw]
        while len(parts) > 2:
            best_idx = -1
            best_rank: int | None = None
            for idx in range(len(parts) - 1):
                cand_rank = bytes_to_rank.get(parts[idx] + parts[idx + 1])
                if cand_rank is not None and (best_rank is None or cand_rank < best_rank):
                    best_rank = cand_rank
                    best_idx = idx
            if best_idx < 0:
                break
            parts[best_idx] = parts[best_idx] + parts[best_idx + 1]
            del parts[best_idx + 1]

        if len(parts) == 2 and parts[0] in bytes_to_rank and parts[1] in bytes_to_rank:
            merges.append([_to_bl(parts[0]), _to_bl(parts[1])])

    return merges


def synthesize_tekken_tokenizer(
    tekken_path: Path,
) -> tuple[dict, dict]:
    """Synthesize portable HF `(tokenizer_json, tokenizer_config_json)` from `tekken.json`.

    Preserves all `num_special_tokens` (default `1,000`, slots `0..999`,
    including `mask_token_id = 999`) and the exact `+num_special_tokens` BPE
    rank offset with zero `trust_remote_code`.
    """
    try:
        doc = json.loads(tekken_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MistralLarge5ConvertError(f"cannot read {tekken_path.name}: {exc}") from None
    if not isinstance(doc, dict):
        raise MistralLarge5ConvertError("tekken.json must be a JSON object")

    cfg = doc.get("config")
    if not isinstance(cfg, dict):
        raise MistralLarge5ConvertError("tekken.json is missing 'config' object")
    raw_vocab = doc.get("vocab")
    if not isinstance(raw_vocab, list) or not raw_vocab:
        raise MistralLarge5ConvertError("tekken.json is missing non-empty 'vocab' list")

    num_special = int(
        cfg.get("default_num_special_tokens", DEFAULT_TEKKEN_NUM_SPECIAL_TOKENS)
    )
    if num_special < 1:
        raise MistralLarge5ConvertError(
            f"tekken.json default_num_special_tokens must be >= 1, got {num_special}"
        )
    split_pattern = cfg.get("pattern")
    if not isinstance(split_pattern, str) or not split_pattern:
        split_pattern = DEFAULT_TEKKEN_PATTERN

    # 1. Special token slots `0 .. num_special - 1` (all slots preserved deterministically).
    special_by_id: dict[int, str] = {}
    raw_specials = doc.get("special_tokens") or ()
    if isinstance(raw_specials, list):
        for item in raw_specials:
            if not isinstance(item, dict):
                continue
            rank = item.get("rank")
            tok_str = item.get("token_str")
            if (
                isinstance(rank, int)
                and not isinstance(rank, bool)
                and 0 <= rank < num_special
                and isinstance(tok_str, str)
                and tok_str
            ):
                special_by_id[rank] = tok_str

    added_tokens: list[dict] = []
    vocab: dict[str, int] = {}
    added_tokens_decoder: dict[str, dict] = {}
    for slot in range(num_special):
        content = special_by_id.get(slot, f"<SPECIAL_{slot}>")
        vocab[content] = slot
        entry = {
            "id": slot,
            "content": content,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
        added_tokens.append(entry)
        added_tokens_decoder[str(slot)] = {
            "content": content,
            "lstrip": False,
            "normalized": False,
            "rstrip": False,
            "single_word": False,
            "special": True,
        }

    # 2. Regular BPE tokens at `id = rank + num_special` (respecting `default_vocab_size` cap).
    default_vocab_size = int(cfg.get("default_vocab_size", 0) or 0)
    max_bpe_tokens = (
        default_vocab_size - num_special if default_vocab_size > num_special else None
    )
    byte_to_char = _bytes_to_unicode()
    bpe_entries: list[tuple[bytes, int]] = []
    for item in raw_vocab:
        if not isinstance(item, dict):
            continue
        rank = item.get("rank")
        tok_b64 = item.get("token_bytes")
        if (
            isinstance(rank, bool)
            or not isinstance(rank, int)
            or rank < 0
            or not isinstance(tok_b64, str)
        ):
            raise MistralLarge5ConvertError(f"invalid tekken.json vocab entry: {item!r}")
        if max_bpe_tokens is not None and rank >= max_bpe_tokens:
            continue
        raw_bytes = base64.b64decode(tok_b64)
        bpe_entries.append((raw_bytes, rank))

    bpe_entries.sort(key=lambda pair: pair[1])
    for raw_bytes, rank in bpe_entries:
        bl_str = "".join(byte_to_char[b] for b in raw_bytes)
        vocab[bl_str] = rank + num_special

    merges = _reconstruct_tekken_bpe_merges(bpe_entries, byte_to_char)

    byte_level = {
        "type": "ByteLevel",
        "add_prefix_space": False,
        "trim_offsets": False,
        "use_regex": False,
    }
    tokenizer_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": split_pattern},
                    "behavior": "Isolated",
                    "invert": False,
                },
                dict(byte_level),
            ],
        },
        "post_processor": dict(byte_level),
        "decoder": dict(byte_level),
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": True,
            "vocab": vocab,
            "merges": merges,
        },
    }

    unk_tok = special_by_id.get(0, "<unk>")
    bos_tok = special_by_id.get(1, "<s>")
    eos_tok = special_by_id.get(2, "</s>")
    pad_tok = special_by_id.get(11, "<pad>")

    tokenizer_config_json = {
        "tokenizer_class": "TokenizersBackend",
        "bos_token": bos_tok,
        "eos_token": eos_tok,
        "unk_token": unk_tok,
        "pad_token": pad_tok,
        "add_bos_token": True,
        "add_eos_token": False,
        "clean_up_tokenization_spaces": False,
        "model_max_length": 1048576,
        "added_tokens_decoder": added_tokens_decoder,
        "chat_template": DEFAULT_MISTRAL_LARGE5_CHAT_TEMPLATE,
    }
    return tokenizer_json, tokenizer_config_json


def _default_pixtral_preprocessor_config(vision_cfg: dict) -> dict:
    return {
        "image_processor_type": "PixtralImageProcessor",
        "do_convert_rgb": True,
        "do_normalize": True,
        "do_rescale": True,
        "do_resize": True,
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_std": [0.26862954, 0.26130258, 0.27577711],
        "patch_size": int(vision_cfg.get("patch_size", 14)),
        "size": {"longest_edge": int(vision_cfg.get("image_size", 1540))},
        "rescale_factor": 1.0 / 255.0,
    }


def _default_pixtral_processor_config(config: dict) -> dict:
    vision_cfg = config.get("vision_config") or {}
    return {
        "processor_class": "PixtralProcessor",
        "patch_size": int(vision_cfg.get("patch_size", 14)),
        "spatial_merge_size": int(
            vision_cfg.get("spatial_merge_size", config.get("spatial_merge_size", 2))
        ),
        "image_token": "[IMG]",
        "image_break_token": "[IMG_BREAK]",
        "image_end_token": "[IMG_END]",
    }


def postprocess_mistral_large5_runtime_files(
    source: Path, out: Path, copied: tuple[str, ...]
) -> tuple[str, ...]:
    """Synthesize canonical `config.json`, `tokenizer.json`, `chat_template.jinja`, and Pixtral configs."""
    emitted = list(copied)

    # 1. Synthesize canonical `config.json` when source only had Megatron `params.json`.
    cfg_path = out / "config.json"
    cfg_doc: dict | None = None
    if cfg_path.is_file():
        try:
            cfg_doc = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise MistralLarge5ConvertError(f"cannot read config.json: {exc}") from None
    elif (source / "params.json").is_file():
        try:
            params_doc = json.loads((source / "params.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise MistralLarge5ConvertError(f"cannot read params.json: {exc}") from None
        cfg_doc = synthesize_config_from_params(params_doc)
        cfg_path.write_text(
            json.dumps(cfg_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        if "config.json" not in emitted:
            emitted.append("config.json")

    # 2. Synthesize portable HF `tokenizer.json` + `tokenizer_config.json` + `chat_template.jinja` from `tekken.json`.
    tekken_path = source / "tekken.json"
    if not (out / "tokenizer.json").is_file() and tekken_path.is_file():
        tok_json, tok_cfg = synthesize_tekken_tokenizer(tekken_path)
        (out / "tokenizer.json").write_text(
            json.dumps(tok_json, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        if "tokenizer.json" not in emitted:
            emitted.append("tokenizer.json")
        if not (out / "tokenizer_config.json").is_file():
            (out / "tokenizer_config.json").write_text(
                json.dumps(tok_cfg, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            if "tokenizer_config.json" not in emitted:
                emitted.append("tokenizer_config.json")

    if not (out / "chat_template.jinja").is_file():
        (out / "chat_template.jinja").write_text(
            DEFAULT_MISTRAL_LARGE5_CHAT_TEMPLATE.rstrip("\n") + "\n",
            encoding="utf-8",
        )
        if "chat_template.jinja" not in emitted:
            emitted.append("chat_template.jinja")

    # 3. Emit Pixtral `preprocessor_config.json` and `processor_config.json` for multimodal checkpoints.
    if isinstance(cfg_doc, dict) and isinstance(cfg_doc.get("vision_config"), dict):
        if not (out / PREPROCESSOR_CONFIG_NAME).is_file():
            (out / PREPROCESSOR_CONFIG_NAME).write_text(
                json.dumps(
                    _default_pixtral_preprocessor_config(cfg_doc["vision_config"]),
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            if PREPROCESSOR_CONFIG_NAME not in emitted:
                emitted.append(PREPROCESSOR_CONFIG_NAME)
        if not (out / PROCESSOR_CONFIG_NAME).is_file():
            (out / PROCESSOR_CONFIG_NAME).write_text(
                json.dumps(
                    _default_pixtral_processor_config(cfg_doc),
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            if PROCESSOR_CONFIG_NAME not in emitted:
                emitted.append(PROCESSOR_CONFIG_NAME)

    return tuple(emitted)


# ---------------------------------------------------------------------------
# Dynamic Precision Presets & `--preserve-sensitive`
# ---------------------------------------------------------------------------


def _boundary_rules(bits: int | None) -> list[PrecisionRule]:
    return [
        PrecisionRule("language_model.model.embed_tokens.weight", bits),
        PrecisionRule("language_model.lm_head.weight", bits),
    ]


def _trunk_attention_and_moe_glue_rules(bits: int | None) -> list[PrecisionRule]:
    return [
        PrecisionRule("language_model.model.layers.*.self_attn.wqkv_gate.weight", bits),
        PrecisionRule("language_model.model.layers.*.self_attn.qkv_proj.weight", bits),
        PrecisionRule("language_model.model.layers.*.self_attn.o_proj.weight", bits),
        PrecisionRule("language_model.model.layers.*.self_attn.indexer.wq_b.weight", bits),
        PrecisionRule("language_model.model.layers.*.mlp.routed_expert_down_proj.weight", bits),
        PrecisionRule("language_model.model.layers.*.mlp.routed_expert_up_proj.weight", bits),
        PrecisionRule("language_model.model.layers.*.mlp.shared_experts.w1.weight", bits),
        PrecisionRule("language_model.model.layers.*.mlp.shared_experts.w2.weight", bits),
        PrecisionRule("language_model.mtp.layers.*.self_attn.qkv_proj.weight", bits),
        PrecisionRule("language_model.mtp.layers.*.self_attn.o_proj.weight", bits),
        PrecisionRule("language_model.mtp.layers.*.self_attn.indexer.wq_b.weight", bits),
        PrecisionRule("language_model.mtp.layers.*.mlp.routed_expert_down_proj.weight", bits),
        PrecisionRule("language_model.mtp.layers.*.mlp.routed_expert_up_proj.weight", bits),
        PrecisionRule("language_model.mtp.layers.*.mlp.shared_experts.w1.weight", bits),
        PrecisionRule("language_model.mtp.layers.*.mlp.shared_experts.w2.weight", bits),
    ]


def _dense_ffn_rules(bits: int | None) -> list[PrecisionRule]:
    return [
        PrecisionRule("language_model.model.layers.*.mlp.w1.weight", bits),
        PrecisionRule("language_model.model.layers.*.mlp.w2.weight", bits),
    ]


def build_dynamic_preset_rules(
    preset: str, num_hidden_layers: int | None = None
) -> tuple[int, tuple[PrecisionRule, ...]]:
    """Return `(base_bits, rules)` for a `mistral_large5` dynamic precision preset.

    Native OCP MXFP4 routed experts (`switch_mlp.{w1,w2}`) are preserved
    losslessly by `mxfp4_passthrough` across all presets; these rules govern
    the non-expert trunk projections.
    """
    del num_hidden_layers
    if preset == "q4-dynamic":
        return 4, tuple(
            [
                *_boundary_rules(8),
                *_trunk_attention_and_moe_glue_rules(6),
                *_dense_ffn_rules(6),
            ]
        )
    if preset == "q5-dynamic":
        return 5, tuple(
            [
                *_boundary_rules(8),
                *_trunk_attention_and_moe_glue_rules(8),
                *_dense_ffn_rules(8),
            ]
        )
    if preset == "q6-dynamic":
        return 6, tuple(
            [
                *_boundary_rules(8),
                *_trunk_attention_and_moe_glue_rules(8),
                *_dense_ffn_rules(8),
            ]
        )
    # `q8-dynamic`: all non-expert trunk projections at Q8G64; untied embed/lm_head
    # preserved in BF16 (matching `clover`/`muse_glimmer`/`minicpm5`); routed experts stay MXFP4.
    return 8, tuple(_boundary_rules(None))


def build_preserve_sensitive_rules(tier: str) -> tuple[PrecisionRule, ...]:
    """Return BF16 (`bits=None`) rules for a `mistral_large5` `--preserve-sensitive` tier."""
    if tier == "gates":
        return (
            PrecisionRule("language_model.model.embed_tokens.weight", None),
            PrecisionRule("language_model.lm_head.weight", None),
            PrecisionRule("language_model.model.layers.*.self_attn.indexer.wq_b.weight", None),
            PrecisionRule("language_model.mtp.layers.*.self_attn.indexer.wq_b.weight", None),
        )
    if tier == "sensitive":
        return (
            *_boundary_rules(None),
            PrecisionRule("language_model.model.layers.*.self_attn.indexer.wq_b.weight", None),
            PrecisionRule("language_model.mtp.layers.*.self_attn.indexer.wq_b.weight", None),
            PrecisionRule("language_model.model.layers.*.mlp.routed_expert_down_proj.weight", None),
            PrecisionRule("language_model.model.layers.*.mlp.routed_expert_up_proj.weight", None),
            PrecisionRule("language_model.mtp.layers.*.mlp.routed_expert_down_proj.weight", None),
            PrecisionRule("language_model.mtp.layers.*.mlp.routed_expert_up_proj.weight", None),
        )
    if tier == "trunk":
        return tuple([*_boundary_rules(None), *_trunk_attention_and_moe_glue_rules(None)])
    if tier == "non-expert":
        return tuple(
            [
                *_boundary_rules(None),
                *_trunk_attention_and_moe_glue_rules(None),
                *_dense_ffn_rules(None),
            ]
        )
    raise ValueError(
        f"unknown --preserve-sensitive tier '{tier}'; "
        f"expected one of {', '.join(PRESERVE_SENSITIVE_TIERS)}"
    )


def build_mistral_large5_profile(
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
    """Build the model profile for a `mistral_large5` checkpoint."""
    text = text_config_of(config)
    linear_layers, full_layers = linear_and_full_layers(text)
    ffn_types = text.get("ffn_layer_types") or ()
    moe_layers = sum(1 for t in ffn_types if t == "moe")
    dense_layers = sum(1 for t in ffn_types if t == "dense")
    text_summary: dict = {
        "model_type": text.get("model_type", MISTRAL_LARGE5_MODEL_TYPE),
        "num_hidden_layers": int(text["num_hidden_layers"]),
        "linear_attention_layers": linear_layers,
        "full_attention_layers": full_layers,
        "moe_layers": moe_layers,
        "dense_layers": dense_layers,
        "hidden_size": int(text["hidden_size"]),
        "intermediate_size": text.get("intermediate_size"),
        "moe_intermediate_size": text.get("moe_intermediate_size"),
        "moe_latent_size": int(text["moe_latent_size"]),
        "n_routed_experts": int(text["n_routed_experts"]),
        "n_shared_experts": int(text.get("n_shared_experts", 1)),
        "num_experts_per_tok": int(text["num_experts_per_tok"]),
        "num_residual_streams": int(text.get("num_residual_streams", 3)),
        "linear_num_householder": int(text.get("linear_num_householder", 3)),
        "index_topk": int(text.get("index_topk", 2048)),
        "num_attention_heads": int(text["num_attention_heads"]),
        "num_key_value_heads": int(text["num_key_value_heads"]),
        "head_dim": int(text["head_dim"]),
        "vocab_size": int(text["vocab_size"]),
        "tie_word_embeddings": bool(text.get("tie_word_embeddings", False)),
    }

    profile_doc = base_profile_doc(
        config,
        metadata,
        weight_map,
        crate_path=MISTRAL_LARGE5_CRATE_PATH,
        text_summary=text_summary,
        alignment=alignment,
        classification=classification,
        runtime_files=runtime_files,
        speculator=speculator,
        drafter=drafter,
        mtp=mtp,
        preserve_sensitive=preserve_sensitive,
    )
    vision = config.get("vision_config")
    if isinstance(vision, dict):
        profile_doc["vision_config"] = dict(vision)
    return profile_doc


def validate_mistral_large5_output(
    out: Path,
    cfg: dict,
    all_tensors: dict[str, tuple[str, str, int, tuple[int, ...]]],
) -> list[tuple[str, str, str]]:
    """Run `mistral_large5`-specific output validation checks."""
    del all_tensors
    findings: list[tuple[str, str, str]] = []
    try:
        validate_mistral_large5_config(cfg)
    except ConfigError as exc:
        findings.append(("config.json", "config", str(exc)))

    if not (out / "tokenizer.json").is_file():
        findings.append(
            ("tokenizer.json", "", "missing portable tokenizer.json for mistral_large5")
        )
    if not (out / "chat_template.jinja").is_file():
        findings.append(
            ("chat_template.jinja", "", "missing chat_template.jinja for mistral_large5")
        )
    return findings


ADAPTER = ModelAdapter(
    name="mistral_large5",
    model_type=MISTRAL_LARGE5_MODEL_TYPE,
    model_types=(MISTRAL_LARGE5_MODEL_TYPE,),
    architectures=(
        MISTRAL_LARGE5_ARCHITECTURE,
        MISTRAL_LARGE5_TEXT_ONLY_ARCHITECTURE,
    ),
    crate_path=MISTRAL_LARGE5_CRATE_PATH,
    manifest_path=MISTRAL_LARGE5_MANIFEST_PATH,
    quantized_classes=MISTRAL_LARGE5_QUANTIZED_CLASSES,
    allows_manifest_exclude=True,
    build_dynamic_preset_rules=build_dynamic_preset_rules,
    build_preserve_sensitive_rules=build_preserve_sensitive_rules,
    validate_config=validate_mistral_large5_config,
    build_profile=build_mistral_large5_profile,
    runtime_files_for_config=runtime_files_for_config,
    runtime_files_for_source=runtime_files_for_source,
    postprocess_runtime_files=postprocess_mistral_large5_runtime_files,
    supports_hadamard=False,
    supports_awq=True,
    supports_mtp=True,
    discover_sources=discover_mistral_large5_sources,
    validate_output=validate_mistral_large5_output,
    card_preserved_items=(
        "`A_log`",
        "`dt_bias`",
        "`conv1d`",
        "wide-residual parameters",
        "MoE routers (`mlp.gate`, `router_biases`)",
    ),
    include_mlx_framework_tag=True,
    default_source_repo=MISTRAL_LARGE5_DEFAULT_SOURCE_REPO,
    default_license=MISTRAL_LARGE5_DEFAULT_LICENSE,
)
