"""Qwen4 MoE (`qwen4_moe` / `qwen4_moe_text`) model adapter and MLX sanitization.

Exports Qwen4 checkpoints in pure `mlx_lm.convert` `sanitize()` layout so
`genie` (`NormWeightCentering::OneCentered`), `mlx-lm`, `mlx-vlm`, `omlx`,
and `splash` all load the converted checkpoint without key or shape mismatch:

- Key normalization:
  - `model.language_model.*` / `language_model.model.*` -> `model.*`
  - `language_model.lm_head.*` -> `lm_head.*`
  - `model.visual.*` / `visual.*` / `model.vision_tower.*` -> `vision_tower.*`
    (recognized by `genie`, `mlx-vlm`, and `omlx`, and ignored cleanly by
    text-only `mlx-lm`)
  - `model.language_model.mtp.*` / `language_model.mtp.*` / `model.mtp.*` -> `mtp.*`
- Pre-folded `+1.0` RMSNorm weights on the 8 zero-centered norm families
  (`q_layernorm`, `k_layernorm`, `q_norm`, `k_norm`, `hc_norm`, `norm_key`,
  `norm_query`, `norm_conv`) whenever the source uses zero-centered layout;
  NEVER shifts `linear_attn.norm.weight`.
- Transposes `conv1d.weight` (`linear_attn` and `ple`) from `[C, 1, K]` to
  MLX `[C, K, 1]`.
- Splits fused `mlp.experts.gate_up_proj` (`[E, 2*I, H]`) and `down_proj`
  into `mlp.switch_mlp.{gate_proj,up_proj,down_proj}.weight` streamingly.
- Merges `attn_hyper_connection` / `mlp_hyper_connection`
  `input_mix_weight_down` + `block_inject_weight` along axis 0 into folded
  `input_mix_weight_down` (`[hc_lowrank + hc_count, hc * H]`), and mirrors
  per-module `config.json` overrides onto `block_inject_weight` so `omlx`'s
  `_from_mlx_lm_layout()` split builds matching bit-width modules.
- Streams PLE `ngram_embedding.shard_{0..N-1}.weight` (or `shards.{0..N-1}`)
  into per-head `ngram_embedding.{0..H-1}` tables with bounded RAM (never
  materializing the multi-GB table) and drops config-rebuilt hash constants.

Pure Python 3.11+ standard library only.
"""

from __future__ import annotations

import base64
import json
import math
import re
import struct
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..quantize import bf16_u16_to_f32, f32_to_bf16_u16
from ..reader import HeaderEntry, SourceHeader, read_payload, read_payload_range
from . import (
    CONVERT_ROOT,
    JOINT_HEAD_CONFIG_NAME,
    JOINT_HEAD_WEIGHTS_NAME,
    JOINT_SCHEMA_MODULE_NAME,
    PREPROCESSOR_CONFIG_NAME,
    PRESERVE_SENSITIVE_TIERS,
    PROCESSOR_CONFIG_NAME,
    ConfigError,
    DiscoveredSources,
    ModelAdapter,
    PrecisionRule,
    base_profile_doc,
    is_clef_checkpoint,
    linear_and_full_layers,
    text_config_of,
)

QWEN4_ARCHITECTURE = "Qwen4MoeForConditionalGeneration"
QWEN4_TEXT_ONLY_ARCHITECTURE = "Qwen4MoeForCausalLM"
QWEN4_MODEL_TYPE = "qwen4_moe"
QWEN4_TEXT_MODEL_TYPE = "qwen4_moe_text"
QWEN4_VISION_MODEL_TYPES = ("qwen4_moe_vision", "qwen4_moe")
QWEN4_CRATE_PATH = "crates/models/qwen4"

QWEN4_MANIFEST_PATH = CONVERT_ROOT / "manifest_qwen4.toml"
QWEN4_QUANTIZED_CLASSES = (
    "moe_expert_projection",
    "ple_embedding",
    "linear_attention_projection",
    "full_attention_projection",
    "hyper_connection_projection",
    "shared_expert_and_ple_projection",
    "embedding_and_head",
)

QWEN4_REQUIRED_TEXT_FIELDS = (
    "num_hidden_layers",
    "hidden_size",
    "moe_intermediate_size",
    "vocab_size",
    "layer_types",
    "num_experts",
    "num_experts_per_tok",
)

# Runtime files for `qwen4_moe` / `qwen4_moe_text` checkpoints.
QWEN4_REQUIRED_RUNTIME_FILES = ("config.json",)
QWEN4_OPTIONAL_RUNTIME_FILES = (
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "tiktoken.model",
    "tokenization_qwen4.py",
    "encoding_qwen4.py",
    "processing_qwen4.py",
    "qwen4_detector.py",
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
)

# Default Qwen4 pre-tokenization pattern including Unicode combining marks `\p{M}`.
DEFAULT_QWEN4_PRETOKENIZE_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|"
    r"\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_GENERATION_TAG_RE = re.compile(
    r"(?P<ltrim>[ \t\r\n]*\{%-|(?:\{%))\s*(?:end)?generation\s*(?P<rtrim>-%\}[ \t\r\n]*|%\})"
)

# Built-in pure-Jinja2 Qwen4 chat template (matches `crates/models/qwen4/src/chat.rs`
# `DEFAULT_QWEN4_CHAT_TEMPLATE` byte-for-byte). Used as a fallback when a
# `tiktoken.model`-only checkpoint provides neither `chat_template.jinja` nor
# `tokenizer_config.json["chat_template"]`.
DEFAULT_QWEN4_CHAT_TEMPLATE = r"""{%- macro render_content(content) -%}
    {%- if content is string -%}
        {{- content -}}
    {%- elif content is iterable and content is not mapping -%}
        {%- for item in content -%}
            {%- if item is string -%}
                {{- item -}}
            {%- elif item.get('type') == 'text' -%}
                {{- item.get('text', '') | default('', true) -}}
            {%- elif item.get('type') in ('image', 'image_url') -%}
                {{- '<|vision_start|><|image_pad|><|vision_end|>' -}}
            {%- elif item.get('type') in ('video', 'video_url') -%}
                {{- '<|vision_start|><|video_pad|><|vision_end|>' -}}
            {%- elif item.get('type') in ('audio', 'audio_url') -%}
                {{- '<|audio_start|><|audio_pad|><|audio_end|>' -}}
            {%- else -%}
                {{- raise_exception('Unexpected content part type ' ~ item.get('type') ~ '. Supported types are text, image, image_url, video, video_url, audio and audio_url.') -}}
            {%- endif -%}
        {%- endfor -%}
    {%- elif content is not none -%}
        {{- content | tojson -}}
    {%- endif -%}
{%- endmacro -%}
{%- macro render_reasoning(reasoning) -%}
    {%- if reasoning is string -%}
        {{- reasoning -}}
    {%- elif reasoning is iterable and reasoning is not mapping -%}
        {%- for item in reasoning -%}
            {%- if item is string -%}
                {{- item -}}
            {%- elif item.get('type') in (none, 'text') -%}
                {{- item.get('text', '') | default('', true) -}}
            {%- else -%}
                {{- item | tojson -}}
            {%- endif -%}
        {%- endfor -%}
    {%- elif reasoning is not none -%}
        {{- reasoning | tojson -}}
    {%- endif -%}
{%- endmacro -%}
{%- macro render_tools(tools) -%}
    {{- '# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n' -}}
    {%- for tool in tools -%}
        {%- if tool is not mapping -%}
            {{- raise_exception('Unexpected tool spec ' ~ tool ~ '. Expected a function schema dict.') -}}
        {%- elif tool.get('type') == 'function' and 'function' in tool -%}
            {{- tool | tojson -}}
        {%- elif 'function' in tool -%}
            {{- ({'type': 'function', 'function': tool['function']}) | tojson -}}
        {%- else -%}
            {{- ({'type': 'function', 'function': tool}) | tojson -}}
        {%- endif -%}
        {{- '\n' -}}
    {%- endfor -%}
    {{- '</tools>\n\nIf you choose to call a function, use exactly this format:\n' -}}
    {{- '<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>' -}}
{%- endmacro -%}
{%- macro render_tool_calls(tool_calls) -%}
    {%- for tool_call in tool_calls -%}
        {%- if tool_call.function is mapping -%}
            {%- set name = tool_call.function.get('name', '') -%}
            {%- set arguments = tool_call.function.get('arguments') -%}
        {%- else -%}
            {%- set name = tool_call.get('name', '') -%}
            {%- set arguments = tool_call.get('arguments') -%}
        {%- endif -%}
        {{- '<tool_call>\n<function=' ~ name ~ '>\n' -}}
        {%- if arguments is mapping -%}
            {%- for arg_name, arg_value in arguments | items -%}
                {{- '<parameter=' ~ (arg_name if arg_name is string else arg_name | tojson) ~ '>\n' -}}
                {{- arg_value if arg_value is string else arg_value | tojson -}}
                {{- '\n</parameter>\n' -}}
            {%- endfor -%}
        {%- elif arguments is not none and (arguments is not string or (arguments | trim) != '') -%}
            {{- raise_exception('Unexpected argument types. Expected dict.') -}}
        {%- endif -%}
        {{- '</function>\n</tool_call>' -}}
    {%- endfor -%}
{%- endmacro -%}
{%- set enable_thinking = enable_thinking | default(none) -%}
{%- if enable_thinking is not none and enable_thinking is not boolean -%}
    {{- raise_exception('Unexpected enable_thinking ' ~ enable_thinking ~ '. Expected true, false or none.') -}}
{%- endif -%}
{%- set reasoning_effort = reasoning_effort | default(none) -%}
{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}
    {{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~ '. Supported efforts are xhigh, high, low and off.') -}}
{%- endif -%}
{%- if enable_thinking is none -%}
    {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- elif enable_thinking -%}
    {%- if reasoning_effort == 'off' -%}
        {{- raise_exception('Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.') -}}
    {%- endif -%}
    {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- else -%}
    {%- if reasoning_effort is not none and reasoning_effort != 'off' -%}
        {{- raise_exception('Conflicting thinking settings: enable_thinking=false with reasoning_effort=' ~ reasoning_effort ~ '.') -}}
    {%- endif -%}
    {%- set effort = 'off' -%}
{%- endif -%}
{%- set preserve_thinking = preserve_thinking | default(true) -%}
{%- if preserve_thinking is not none and preserve_thinking is not boolean -%}
    {{- raise_exception('Unexpected preserve_thinking ' ~ preserve_thinking ~ '. Expected true, false or none.') -}}
{%- endif -%}
{%- set preserve_thinking = true if preserve_thinking is none else preserve_thinking -%}
{{- '<|im_start|>system\n' + 'Reasoning effort is set to ' + effort + '.' -}}
{%- if tools -%}
    {{- '\n\n' -}}
    {{- render_tools(tools) -}}
{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- set order = namespace(messages=[], call_ids=[], pending=[], unresolved=false) -%}
{%- for message in messages + [none] -%}
    {%- if message is none or message.get('role') != 'tool' -%}
        {%- if not order.unresolved -%}
            {%- set order.pending = order.pending | sort(attribute='position') -%}
        {%- endif -%}
        {%- for item in order.pending -%}
            {%- set order.messages = order.messages + [item.message] -%}
        {%- endfor -%}
        {%- set order.pending = [] -%}
        {%- set order.unresolved = false -%}
        {%- if message is not none -%}
            {%- if message.get('role') == 'assistant' -%}
                {%- set order.call_ids = [] -%}
                {%- for call in message.get('tool_calls') or [] -%}
                    {%- if call is mapping and call.get('id') is not none -%}
                        {%- set order.call_ids = order.call_ids + [call.id | string] -%}
                    {%- endif -%}
                {%- endfor -%}
            {%- endif -%}
            {%- set order.messages = order.messages + [message] -%}
        {%- endif -%}
    {%- else -%}
        {%- set content = message.get('content') -%}
        {%- if content is iterable and content is not string and content is not mapping -%}
            {%- for part in content -%}
                {%- if part is not string and (part is not mapping or part.get('type') != 'text') -%}
                    {%- set order.unresolved = true -%}
                {%- endif -%}
            {%- endfor -%}
        {%- elif content is not none and content is not string -%}
            {%- set order.unresolved = true -%}
        {%- endif -%}
        {%- set cid = message.get('tool_call_id') -%}
        {%- set match = namespace(position=none) -%}
        {%- for call_id in order.call_ids -%}
            {%- if cid is not none and call_id == (cid | string) and match.position is none -%}
                {%- set match.position = loop.index0 -%}
            {%- endif -%}
        {%- endfor -%}
        {%- if match.position is none -%}
            {%- set order.unresolved = true -%}
        {%- endif -%}
        {%- set order.pending = order.pending + [{'position': match.position, 'message': message}] -%}
    {%- endif -%}
{%- endfor -%}
{%- set messages = order.messages -%}
{%- set ns = namespace(last_user=-1) -%}
{%- if not preserve_thinking -%}
    {%- for message in messages -%}
        {%- if message.get('role') == 'user' -%}
            {%- set ns.last_user = loop.index0 -%}
        {%- endif -%}
    {%- endfor -%}
{%- endif -%}
{%- for message in messages -%}
    {%- set role = 'system' if message.get('role') == 'developer' else message.get('role') -%}
    {%- if role in ('system', 'user') -%}
        {{- '<|im_start|>' + role + '\n' + render_content(message.get('content')) + '<|im_end|>\n' -}}
    {%- elif role == 'assistant' -%}
        {%- if not preserve_thinking and loop.index0 < ns.last_user -%}
            {%- set reasoning = '' -%}
        {%- elif 'reasoning_content' in message -%}
            {%- set reasoning = render_reasoning(message['reasoning_content']) | trim -%}
        {%- elif 'reasoning' in message -%}
            {%- set reasoning = render_reasoning(message['reasoning']) | trim -%}
        {%- else -%}
            {%- set reasoning = '' -%}
        {%- endif -%}
        {%- set content = render_content(message.get('content')) | trim -%}
        {{- '<|im_start|>assistant\n' -}}
        {{- '<think>' + reasoning + '</think>' + content -}}
        {%- if message.get('tool_calls') -%}
            {{- render_tool_calls(message['tool_calls']) -}}
        {%- endif -%}
        {{- '<|im_end|>\n' -}}
    {%- elif role == 'tool' -%}
        {{- '<|im_start|>tool\n' + render_content(message.get('content')) + '\n<|im_end|>\n' -}}
    {%- else -%}
        {{- raise_exception('Unexpected message role ' ~ message.get('role') ~ '. Supported roles are system, developer, user, assistant and tool.') -}}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|im_start|>assistant\n' -}}
    {{- '<think>' -}}
    {%- if effort == 'off' -%}
        {{- '</think>' -}}
    {%- endif -%}
{%- endif -%}"""

# The 8 Qwen4 norm families stored as `w` for `(1 + w)` in raw HF / mlx-vlm
# checkpoints. `linear_attn.norm.weight` is strictly excluded (always 1-centered).
QWEN4_ZERO_CENTERED_NORM_SUFFIXES = (
    "q_layernorm.weight",
    "k_layernorm.weight",
    "q_norm.weight",
    "k_norm.weight",
    "hc_norm.weight",
    "norm_key.weight",
    "norm_query.weight",
    "norm_conv.weight",
)

QWEN4_NGRAM_CONSTANT_SUFFIXES = (
    "ple_embedding.layer_multipliers",
    "ple_embedding.ngram_heads_vocab_sizes",
    "ple_embedding.ngram_heads_offsets",
)

_EXPERT_PROJS = ("gate_proj", "up_proj", "down_proj")


def is_qwen4_config(config: dict) -> bool:
    """Return True when `config` describes a `qwen4_moe` / `qwen4_moe_text` checkpoint."""
    return (
        config.get("model_type") in (QWEN4_MODEL_TYPE, QWEN4_TEXT_MODEL_TYPE)
        or config.get("architectures") in ([QWEN4_ARCHITECTURE], [QWEN4_TEXT_ONLY_ARCHITECTURE])
    )


def runtime_files_for_config(config: dict) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return `(required, optional)` runtime files for a Qwen4 config."""
    del config
    return QWEN4_REQUIRED_RUNTIME_FILES, QWEN4_OPTIONAL_RUNTIME_FILES


def runtime_files_for_source(
    config: dict, source: Path
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return `(required, optional)` runtime files inspecting `source` for Clef and processor configs."""
    if not is_clef_checkpoint(source):
        return QWEN4_REQUIRED_RUNTIME_FILES, QWEN4_OPTIONAL_RUNTIME_FILES

    is_vlm = isinstance(config.get("vision_config"), dict)
    has_processor_cfg = (source / PROCESSOR_CONFIG_NAME).is_file()
    required: list[str] = [
        *QWEN4_REQUIRED_RUNTIME_FILES,
        JOINT_HEAD_CONFIG_NAME,
        JOINT_HEAD_WEIGHTS_NAME,
    ]
    optional: list[str] = [
        *QWEN4_OPTIONAL_RUNTIME_FILES,
        JOINT_SCHEMA_MODULE_NAME,
    ]
    if is_vlm or has_processor_cfg:
        required.append(
            PROCESSOR_CONFIG_NAME if has_processor_cfg else PREPROCESSOR_CONFIG_NAME
        )
        optional = [fname for fname in optional if fname not in required]
    return tuple(required), tuple(optional)


def validate_qwen4_config(document: dict) -> None:
    """Validate a `qwen4_moe` / `qwen4_moe_text` `config.json` document."""
    architectures = document.get("architectures")
    if architectures == [QWEN4_ARCHITECTURE]:
        if document.get("model_type") != QWEN4_MODEL_TYPE:
            raise ConfigError(
                f"model_type is {document.get('model_type')!r}; expected "
                f"{QWEN4_MODEL_TYPE!r}"
            )
        text = document.get("text_config")
        if not isinstance(text, dict):
            raise ConfigError("text_config is missing")
        text_mt = text.get("model_type", QWEN4_TEXT_MODEL_TYPE)
        if text_mt not in (QWEN4_TEXT_MODEL_TYPE, QWEN4_MODEL_TYPE):
            raise ConfigError(
                f"text_config.model_type is {text_mt!r}; expected "
                f"{QWEN4_TEXT_MODEL_TYPE!r}"
            )
        vision = document.get("vision_config")
        if vision is not None:
            if (
                not isinstance(vision, dict)
                or vision.get("model_type") not in QWEN4_VISION_MODEL_TYPES
            ):
                raise ConfigError(
                    f"vision_config.model_type is "
                    f"{vision.get('model_type') if isinstance(vision, dict) else vision!r}; "
                    f"this converter serves only {QWEN4_VISION_MODEL_TYPES!r}"
                )
        for field in QWEN4_REQUIRED_TEXT_FIELDS:
            if field not in text:
                raise ConfigError(f"text_config.{field} is missing")
        linear_and_full_layers(text)
        return

    top_mt = document.get("model_type")
    if top_mt not in (QWEN4_TEXT_MODEL_TYPE, QWEN4_MODEL_TYPE):
        raise ConfigError(
            f"model_type is {top_mt!r}; expected "
            f"{QWEN4_TEXT_MODEL_TYPE!r} or {QWEN4_MODEL_TYPE!r}"
        )
    text = text_config_of(document)
    for field in QWEN4_REQUIRED_TEXT_FIELDS:
        if field not in text:
            raise ConfigError(f"text_config.{field} is missing")
    linear_and_full_layers(text)


def _gates_rules(bits: int | None) -> list[PrecisionRule]:
    """Rules for Qwen4 GDN gates, QSA block indexer, shared expert gate, and embeddings."""
    return [
        PrecisionRule("model.embed_tokens.weight", bits),
        PrecisionRule("model.layers.*.self_attn.indexer.index_qk_proj.weight", bits),
        PrecisionRule("model.layers.*.linear_attn.in_proj_a.weight", bits),
        PrecisionRule("model.layers.*.linear_attn.in_proj_b.weight", bits),
        PrecisionRule("model.layers.*.mlp.shared_expert_gate.weight", bits),
    ]


def _sensitive_rules(bits: int | None) -> list[PrecisionRule]:
    """Rules for Qwen4 boundary layers, QSA block indexer, GDN gates, and shared gate."""
    return [
        *_gates_rules(bits),
        PrecisionRule("lm_head.weight", bits),
    ]


def _hyper_connection_rules(bits: int | None) -> list[PrecisionRule]:
    """Rules for Qwen4 hyper-connection stream mixers."""
    return [
        PrecisionRule(
            "model.layers.*.attn_hyper_connection.input_mix_weight_down.weight", bits
        ),
        PrecisionRule(
            "model.layers.*.attn_hyper_connection.input_mix_weight_up.weight", bits
        ),
        PrecisionRule(
            "model.layers.*.mlp_hyper_connection.input_mix_weight_down.weight", bits
        ),
        PrecisionRule(
            "model.layers.*.mlp_hyper_connection.input_mix_weight_up.weight", bits
        ),
        PrecisionRule("model.hyper_connection_mixer.input_mix_weight_down.weight", bits),
        PrecisionRule("model.hyper_connection_mixer.input_mix_weight_up.weight", bits),
    ]


def _trunk_rules(bits: int | None) -> list[PrecisionRule]:
    """Rules for Qwen4 QSA/GDN attention, shared experts, and PLE projections."""
    return [
        PrecisionRule("model.layers.*.self_attn.q_proj.weight", bits),
        PrecisionRule("model.layers.*.self_attn.k_proj.weight", bits),
        PrecisionRule("model.layers.*.self_attn.v_proj.weight", bits),
        PrecisionRule("model.layers.*.self_attn.o_proj.weight", bits),
        PrecisionRule("model.layers.*.linear_attn.in_proj_qkv.weight", bits),
        PrecisionRule("model.layers.*.linear_attn.in_proj_z.weight", bits),
        PrecisionRule("model.layers.*.linear_attn.out_proj.weight", bits),
        PrecisionRule("model.layers.*.mlp.shared_expert.*_proj.weight", bits),
        PrecisionRule("model.layers.*.ple.key_proj.weight", bits),
        PrecisionRule("model.layers.*.ple.value_proj.weight", bits),
    ]


def build_dynamic_preset_rules(
    preset: str, num_hidden_layers: int | None = None
) -> tuple[int, tuple[PrecisionRule, ...]]:
    """Return `(base_bits, rules)` for a Qwen4 dynamic precision preset."""
    del num_hidden_layers
    if preset == "q4-dynamic":
        # Routed experts & PLE n-gram tables at Q4G64; QSA/GDN/shared-expert/PLE
        # projections at Q6G64; embeddings, lm_head, indexer, GDN gates, shared
        # expert gate, and hyper-connections at Q8G64.
        rules = [
            *_trunk_rules(6),
            *_hyper_connection_rules(8),
            *_sensitive_rules(8),
        ]
        return 4, tuple(rules)
    if preset == "q5-dynamic":
        # Routed experts & PLE n-gram tables at Q5G64; all attention, GDN,
        # hyper-connection, shared-expert, PLE, and boundary modules at Q8G64.
        rules = [
            *_trunk_rules(8),
            *_hyper_connection_rules(8),
            *_sensitive_rules(8),
        ]
        return 5, tuple(rules)
    if preset == "q6-dynamic":
        # Routed experts & PLE n-gram tables at Q6G64; trunk, HC, and boundary at Q8G64.
        rules = [
            *_trunk_rules(8),
            *_hyper_connection_rules(8),
            *_sensitive_rules(8),
        ]
        return 6, tuple(rules)
    # `q8-dynamic`: routed experts, PLE, trunk, and HC at Q8G64; sensitive
    # boundary/indexer/gates preserved in BF16.
    return 8, tuple(_sensitive_rules(None))


def build_preserve_sensitive_rules(tier: str) -> tuple[PrecisionRule, ...]:
    """Return BF16 (`bits=None`) rules for a Qwen4 `--preserve-sensitive` tier."""
    if tier == "gates":
        return tuple(_gates_rules(None))
    if tier == "sensitive":
        return tuple([*_sensitive_rules(None), *_hyper_connection_rules(None)])
    if tier == "trunk":
        return tuple([*_gates_rules(None), *_trunk_rules(None)])
    if tier == "non-expert":
        return tuple(
            [*_sensitive_rules(None), *_hyper_connection_rules(None), *_trunk_rules(None)]
        )
    raise ValueError(
        f"unknown --preserve-sensitive tier '{tier}'; "
        f"expected one of {', '.join(PRESERVE_SENSITIVE_TIERS)}"
    )


def strip_jinja_generation_tags(template: str) -> str:
    """Remove HF `{% generation %}` / `{% endgeneration %}` extension tags for pure Jinja2."""
    return _GENERATION_TAG_RE.sub("", template)


def _bytes_to_unicode() -> tuple[str, ...]:
    """Return the canonical 256-entry GPT-2 / Hugging Face ByteLevel unicode alphabet."""
    direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    table = [""] * 256
    extra = 0
    for byte_val in range(256):
        if byte_val in direct:
            table[byte_val] = chr(byte_val)
        else:
            table[byte_val] = chr(256 + extra)
            extra += 1
    return tuple(table)


def _parse_tiktoken_model(path: Path) -> list[tuple[bytes, int]]:
    """Parse `<base64_token> <rank>` lines from a `tiktoken.model` file."""
    entries: list[tuple[bytes, int]] = []
    seen_bytes: set[bytes] = set()
    seen_ranks: set[int] = set()
    for lineno, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 2:
            raise Qwen4ConvertError(
                f"{path.name}:{lineno}: expected '<base64> <rank>', got {raw_line!r}"
            )
        b64_token, rank_str = parts
        try:
            raw_bytes = base64.b64decode(b64_token, validate=True)
        except Exception as exc:  # noqa: BLE001
            raise Qwen4ConvertError(
                f"{path.name}:{lineno}: invalid base64 token: {exc}"
            ) from None
        try:
            rank = int(rank_str)
        except ValueError:
            raise Qwen4ConvertError(
                f"{path.name}:{lineno}: invalid rank {rank_str!r}"
            ) from None
        if rank < 0:
            raise Qwen4ConvertError(
                f"{path.name}:{lineno}: rank must be non-negative, got {rank}"
            )
        if raw_bytes in seen_bytes or rank in seen_ranks:
            raise Qwen4ConvertError(
                f"{path.name}:{lineno}: duplicate tiktoken entry for rank {rank}"
            )
        seen_bytes.add(raw_bytes)
        seen_ranks.add(rank)
        entries.append((raw_bytes, rank))
    if not entries:
        raise Qwen4ConvertError(f"{path.name} holds no BPE entries")
    entries.sort(key=lambda item: item[1])
    return entries


def _reconstruct_bpe_merges(
    entries: list[tuple[bytes, int]], byte_to_char: tuple[str, ...]
) -> list[list[str]]:
    """Reconstruct ascending-rank binary BPE merges from a sorted tiktoken table.

    For each multi-byte token of rank `r`, runs greedy lower-rank Tiktoken BPE
    using only ranks `< r`. Emits `[left, right]` only when lower-rank BPE
    yields exact 2 pieces; tokens collapsing to `!= 2` pieces (such as unmerged
    CJK phrases) are retained in `model.vocab` and handled via `ignore_merges`.
    """
    bytes_to_rank: dict[bytes, int] = {raw: rank for raw, rank in entries}
    single_bytes = tuple(bytes([b]) for b in range(256))
    bl_cache: dict[bytes, str] = {
        single_bytes[b]: byte_to_char[b] for b in range(256)
    }

    def _to_bl(raw: bytes) -> str:
        cached = bl_cache.get(raw)
        if cached is not None:
            return cached
        rendered = "".join(byte_to_char[b] for b in raw)
        bl_cache[raw] = rendered
        return rendered

    merges: list[list[str]] = []
    for raw, rank in entries:
        length = len(raw)
        if length < 2:
            continue
        if length == 2:
            left = single_bytes[raw[0]]
            right = single_bytes[raw[1]]
            if left in bytes_to_rank and right in bytes_to_rank:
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

        if (
            len(parts) == 2
            and parts[0] in bytes_to_rank
            and parts[1] in bytes_to_rank
        ):
            merges.append([_to_bl(parts[0]), _to_bl(parts[1])])

    return merges


def synthesize_qwen4_tokenizer_json(
    tiktoken_path: Path,
    tokenizer_config: dict,
    *,
    added_tokens_path: Path | None = None,
) -> dict:
    """Synthesize a pure-stdlib Hugging Face `tokenizer.json` from `tiktoken.model`."""
    entries = _parse_tiktoken_model(tiktoken_path)
    byte_to_char = _bytes_to_unicode()

    vocab: dict[str, int] = {
        "".join(byte_to_char[b] for b in raw): rank for raw, rank in entries
    }
    merges = _reconstruct_bpe_merges(entries, byte_to_char)

    added_by_id: dict[int, dict] = {}
    if added_tokens_path is not None and added_tokens_path.is_file():
        extra_added = json.loads(added_tokens_path.read_text(encoding="utf-8"))
        if isinstance(extra_added, dict):
            for content, tok_id in extra_added.items():
                if isinstance(content, str) and isinstance(tok_id, int) and not isinstance(tok_id, bool):
                    added_by_id[tok_id] = {
                        "id": tok_id,
                        "content": content,
                        "single_word": False,
                        "lstrip": False,
                        "rstrip": False,
                        "normalized": False,
                        "special": True,
                    }

    raw_decoder = tokenizer_config.get("added_tokens_decoder")
    if isinstance(raw_decoder, dict):
        for id_str, entry in raw_decoder.items():
            if not isinstance(entry, dict):
                continue
            content = entry.get("content")
            if not isinstance(content, str):
                continue
            try:
                tok_id = int(id_str)
            except (TypeError, ValueError):
                continue
            added_by_id[tok_id] = {
                "id": tok_id,
                "content": content,
                "single_word": bool(entry.get("single_word", False)),
                "lstrip": bool(entry.get("lstrip", False)),
                "rstrip": bool(entry.get("rstrip", False)),
                "normalized": bool(entry.get("normalized", False)),
                "special": bool(entry.get("special", True)),
            }

    added_tokens = [added_by_id[tid] for tid in sorted(added_by_id)]

    split_regex = tokenizer_config.get("pretokenize_regex")
    if not isinstance(split_regex, str) or not split_regex:
        split_regex = DEFAULT_QWEN4_PRETOKENIZE_REGEX

    byte_level = {
        "type": "ByteLevel",
        "add_prefix_space": False,
        "trim_offsets": False,
        "use_regex": False,
    }
    return {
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
                    "pattern": {"Regex": split_regex},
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


def _strip_chat_template_in_config(tok_cfg: dict) -> tuple[bool, str | None]:
    """Strip HF `{% generation %}` tags from `tok_cfg["chat_template"]` in place.

    Returns `(changed, fallback_template_text)`.
    """
    changed = False
    template_text: str | None = None
    raw_chat_template = tok_cfg.get("chat_template")
    if isinstance(raw_chat_template, str):
        cleaned = strip_jinja_generation_tags(raw_chat_template)
        changed = cleaned != raw_chat_template
        if cleaned.strip():
            tok_cfg["chat_template"] = cleaned
            template_text = cleaned
        else:
            tok_cfg.pop("chat_template", None)
    elif isinstance(raw_chat_template, list):
        cleaned_list = []
        for item in raw_chat_template:
            if isinstance(item, dict) and isinstance(item.get("template"), str):
                orig_tpl = item["template"]
                cleaned_tpl = strip_jinja_generation_tags(orig_tpl)
                if cleaned_tpl != orig_tpl:
                    changed = True
                cleaned_item = dict(item)
                cleaned_item["template"] = cleaned_tpl
                cleaned_list.append(cleaned_item)
                if cleaned_tpl.strip() and (
                    template_text is None or item.get("name") == "default"
                ):
                    template_text = cleaned_tpl
            else:
                cleaned_list.append(item)
        if template_text is not None:
            tok_cfg["chat_template"] = cleaned_list
        else:
            tok_cfg.pop("chat_template", None)
    elif raw_chat_template is None:
        tok_cfg.pop("chat_template", None)
    return changed, template_text


def postprocess_qwen4_runtime_files(
    source: Path, out: Path, copied: tuple[str, ...]
) -> tuple[str, ...]:
    """Strip HF Jinja extension tags and synthesize HF `tokenizer.json` for `tiktoken.model`-only Qwen4 sources."""
    tiktoken_path = source / "tiktoken.model"
    tok_cfg_path = out / "tokenizer_config.json"
    jinja_path = out / "chat_template.jinja"

    should_synthesize = (
        not (out / "tokenizer.json").is_file()
        and not (source / "tokenizer-compat").is_dir()
        and tiktoken_path.is_file()
        and tok_cfg_path.is_file()
    )
    if not should_synthesize:
        if jinja_path.is_file():
            raw_jinja = jinja_path.read_bytes().decode("utf-8")
            cleaned_jinja = strip_jinja_generation_tags(raw_jinja)
            if cleaned_jinja != raw_jinja:
                jinja_path.write_bytes(cleaned_jinja.encode("utf-8"))
        if tok_cfg_path.is_file():
            tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
            if not isinstance(tok_cfg, dict):
                raise Qwen4ConvertError("tokenizer_config.json must be a JSON object")
            updated_cfg = dict(tok_cfg)
            changed, _ = _strip_chat_template_in_config(updated_cfg)
            if changed:
                tok_cfg_path.write_text(
                    json.dumps(updated_cfg, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
        return copied

    tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
    if not isinstance(tok_cfg, dict):
        raise Qwen4ConvertError("tokenizer_config.json must be a JSON object")

    added_tokens_path = source / "added_tokens.json"
    tokenizer_doc = synthesize_qwen4_tokenizer_json(
        tiktoken_path,
        tok_cfg,
        added_tokens_path=added_tokens_path if added_tokens_path.is_file() else None,
    )
    (out / "tokenizer.json").write_text(
        json.dumps(tokenizer_doc, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    # Strip custom auto_map and switch to TokenizersBackend so MLX / HF loaders
    # work without trust_remote_code=True.
    updated_cfg = dict(tok_cfg)
    updated_cfg.pop("auto_map", None)
    updated_cfg["tokenizer_class"] = "TokenizersBackend"
    _, template_text = _strip_chat_template_in_config(updated_cfg)

    tok_cfg_path.write_text(
        json.dumps(updated_cfg, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    emitted = list(copied)
    if "tokenizer.json" not in emitted:
        emitted.append("tokenizer.json")

    if jinja_path.is_file():
        raw_jinja = jinja_path.read_bytes().decode("utf-8")
        cleaned_jinja = strip_jinja_generation_tags(raw_jinja)
        if cleaned_jinja.strip():
            if cleaned_jinja != raw_jinja:
                jinja_path.write_bytes(cleaned_jinja.encode("utf-8"))
            if "chat_template.jinja" not in emitted:
                emitted.append("chat_template.jinja")
            return tuple(emitted)

    if template_text and template_text.strip():
        jinja_path.write_text(template_text, encoding="utf-8")
    else:
        jinja_path.write_text(
            DEFAULT_QWEN4_CHAT_TEMPLATE.rstrip("\n") + "\n",
            encoding="utf-8",
        )
    if "chat_template.jinja" not in emitted:
        emitted.append("chat_template.jinja")

    return tuple(emitted)


def build_qwen4_profile(
    config: dict,
    metadata: dict,
    weight_map: dict,
    *,
    alignment: int,
    classification: Any,
    runtime_files: tuple[str, ...],
    speculator: dict | None,
    drafter: dict | None,
    mtp: dict | None,
    preserve_sensitive: str | None = None,
) -> dict:
    """Build the model profile for a `qwen4_moe` / `qwen4_moe_text` checkpoint."""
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
        "hc_count": int(text.get("hc_count", 4)),
        "hc_lowrank": int(text.get("hc_lowrank", 256)),
        "ple_layer_ids": list(text.get("ple_layer_ids") or ()),
        "num_attention_heads": text.get("num_attention_heads"),
        "num_key_value_heads": text.get("num_key_value_heads"),
        "head_dim": text.get("head_dim"),
        "vocab_size": int(text["vocab_size"]),
        "tie_word_embeddings": text.get("tie_word_embeddings", False),
    }

    profile_doc = base_profile_doc(
        config,
        metadata,
        weight_map,
        crate_path=QWEN4_CRATE_PATH,
        text_summary=text_summary,
        alignment=alignment,
        classification=classification,
        runtime_files=runtime_files,
        speculator=speculator,
        drafter=drafter,
        mtp=mtp,
        preserve_sensitive=preserve_sensitive,
    )
    profile_doc["norm_weight_centering"] = "one_centered"
    vision = config.get("vision_config")
    if isinstance(vision, dict):
        profile_doc["vision_config"] = dict(vision)
    return profile_doc


def _parse_ngram_shard_key(key: str) -> tuple[str, int, int] | None:
    """Parse `model.layers.{L}.ple.ple_embedding.ngram_embedding.{shard_N|shards.N}.weight`."""
    parts = key.split(".")
    if (
        len(parts) == 8
        and parts[0] == "model"
        and parts[1] == "layers"
        and parts[2].isdigit()
        and parts[3] == "ple"
        and parts[4] == "ple_embedding"
        and parts[5] == "ngram_embedding"
        and parts[6].startswith("shard_")
        and parts[6][len("shard_") :].isdigit()
        and parts[7] == "weight"
    ):
        prefix = ".".join(parts[:6])
        return prefix, int(parts[2]), int(parts[6][len("shard_") :])
    if (
        len(parts) == 9
        and parts[0] == "model"
        and parts[1] == "layers"
        and parts[2].isdigit()
        and parts[3] == "ple"
        and parts[4] == "ple_embedding"
        and parts[5] == "ngram_embedding"
        and parts[6] == "shards"
        and parts[7].isdigit()
        and parts[8] == "weight"
    ):
        prefix = ".".join(parts[:6])
        return prefix, int(parts[2]), int(parts[7])
    return None


def _parse_unstacked_expert_key(key: str) -> tuple[int, int, str] | None:
    """Parse `model.layers.{L}.mlp.experts.{E}.{proj}.weight`."""
    parts = key.split(".")
    if (
        len(parts) == 8
        and parts[0] == "model"
        and parts[1] == "layers"
        and parts[2].isdigit()
        and parts[3] == "mlp"
        and parts[4] == "experts"
        and parts[5].isdigit()
        and parts[6] in _EXPERT_PROJS
        and parts[7] == "weight"
    ):
        return int(parts[2]), int(parts[5]), parts[6]
    return None


def _parse_hc_down_override_key(key: str) -> str | None:
    """Return `model.layers.{L}.{attn|mlp}_hyper_connection` when `key` is its down override."""
    parts = key.split(".")
    if (
        len(parts) == 5
        and parts[0] == "model"
        and parts[1] == "layers"
        and parts[2].isdigit()
        and parts[3] in ("attn_hyper_connection", "mlp_hyper_connection")
        and parts[4] == "input_mix_weight_down"
    ):
        return ".".join(parts[:4])
    return None


def _parse_ple_head_override_key(key: str) -> tuple[str, str] | None:
    """Parse `model.layers.{L}.ple.ple_embedding.ngram_embedding.{H}`."""
    parts = key.split(".")
    if (
        len(parts) == 7
        and parts[0] == "model"
        and parts[1] == "layers"
        and parts[2].isdigit()
        and parts[3] == "ple"
        and parts[4] == "ple_embedding"
        and parts[5] == "ngram_embedding"
        and parts[6].isdigit()
    ):
        return ".".join(parts[:6]), parts[6]
    return None


def _parse_ple_shard_override_key(key: str) -> tuple[str, str] | None:
    """Parse `model.layers.{L}.ple.ple_embedding.ngram_embedding.shards.{H}`."""
    parts = key.split(".")
    if (
        len(parts) == 8
        and parts[0] == "model"
        and parts[1] == "layers"
        and parts[2].isdigit()
        and parts[3] == "ple"
        and parts[4] == "ple_embedding"
        and parts[5] == "ngram_embedding"
        and parts[6] == "shards"
        and parts[7].isdigit()
    ):
        return ".".join(parts[:6]), parts[7]
    return None


_DTYPE_ITEM_BYTES = {
    "BF16": 2,
    "F16": 2,
    "F32": 4,
    "I64": 8,
    "I32": 4,
    "U32": 4,
    "U8": 1,
}


class Qwen4ConvertError(Exception):
    """A Qwen4 checkpoint violates expected tensor layout or config invariants."""


@dataclass(frozen=True)
class RowSliceSegment:
    """One contiguous byte span of rows inside a source safetensors tensor."""

    shard_name: str
    shard_path: Path
    header: SourceHeader
    entry: HeaderEntry
    byte_offset: int
    row_count: int
    row_bytes: int


@dataclass(frozen=True)
class VirtualTensorSpec:
    """One canonical source tensor backed by one or more source segments."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    nbytes: int
    host_shard: str
    segments: tuple[RowSliceSegment, ...]
    fold_norm_plus_one: bool = False
    transpose_conv1d: bool = False
    qscale_segment: RowSliceSegment | None = None
    qscale_segments: tuple[RowSliceSegment | None, ...] = ()
    permute_rope_heads: int | None = None


def is_qwen4_zero_centered_norm(key: str) -> bool:
    """Return True when `key` belongs to the 8 zero-centered Qwen4 norm families."""
    if key.endswith(".linear_attn.norm.weight"):
        return False
    return key.endswith(QWEN4_ZERO_CENTERED_NORM_SUFFIXES)


def source_uses_zero_centered_norms(raw_keys: Iterable[str]) -> bool:
    """Detect whether the source checkpoint stores zero-centered `(1 + w)` norms.

    Matches `mlx_lm/models/qwen4_exp/checkpoint.py` and Genie's
    `crates/models/qwen4/src/weights.rs` (`detect_norm_weight_centering`):
    HF (`model.language_model.*`) and mlx-vlm flat-PLE (`language_model.*`
    with `.ngram_embedding.shards.`) checkpoints store residual `w`;
    pre-sanitized `mlx-lm` checkpoints already store `1 + w`.
    """
    return any(
        k.startswith("model.language_model.")
        or (k.startswith("language_model.") and ".ngram_embedding.shards." in k)
        for k in raw_keys
    )


def canonicalize_qwen4_key(key: str) -> str:
    """Normalize a Qwen4 source key into universal MLX layout."""
    for mtp_prefix in (
        "model.language_model.mtp.",
        "language_model.mtp.",
        "model.mtp.",
    ):
        if key.startswith(mtp_prefix):
            return "mtp." + key[len(mtp_prefix) :]
    if key.startswith("mtp."):
        return key
    if key.startswith("model.visual."):
        return "vision_tower." + key[len("model.visual.") :]
    if key.startswith("visual."):
        return "vision_tower." + key[len("visual.") :]
    if key.startswith("model.vision_tower."):
        return "vision_tower." + key[len("model.vision_tower.") :]
    if key.startswith("vision_tower."):
        return key
    if key.startswith("model.language_model."):
        return "model." + key[len("model.language_model.") :]
    if key.startswith("language_model.model."):
        return "model." + key[len("language_model.model.") :]
    if key.startswith("language_model.lm_head."):
        return "lm_head." + key[len("language_model.lm_head.") :]
    if key.startswith("language_model."):
        return key[len("language_model.") :]
    return key


def should_transpose_conv1d(key: str, shape: tuple[int, ...]) -> tuple[int, ...] | None:
    """Return MLX `[C, K, 1]` shape when a Qwen4 `conv1d.weight` is `[C, 1, K]`."""
    if key.endswith("conv1d.weight") and len(shape) == 3 and shape[1] == 1 and shape[2] > 1:
        return (shape[0], shape[2], 1)
    return None


def fold_one_payload(payload: bytes | bytearray, dtype: str) -> bytes:
    """Add `+1.0` elementwise in FP32 and round back to `dtype` (`BF16`/`F32`/`F16`)."""
    if dtype == "BF16":
        if len(payload) % 2 != 0:
            raise Qwen4ConvertError(f"BF16 norm payload has odd byte count {len(payload)}")
        count = len(payload) // 2
        vals = struct.unpack(f"<{count}H", payload)
        out = [f32_to_bf16_u16(bf16_u16_to_f32(u) + 1.0) for u in vals]
        return struct.pack(f"<{count}H", *out)
    if dtype == "F32":
        if len(payload) % 4 != 0:
            raise Qwen4ConvertError(f"F32 norm payload has unaligned byte count {len(payload)}")
        count = len(payload) // 4
        vals = struct.unpack(f"<{count}f", payload)
        return struct.pack(f"<{count}f", *(v + 1.0 for v in vals))
    if dtype == "F16":
        if len(payload) % 2 != 0:
            raise Qwen4ConvertError(f"F16 norm payload has odd byte count {len(payload)}")
        count = len(payload) // 2
        vals = struct.unpack(f"<{count}e", payload)
        return struct.pack(f"<{count}e", *(float(v) + 1.0 for v in vals))
    raise Qwen4ConvertError(f"cannot fold +1.0 into unsupported norm dtype '{dtype}'")


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    limit = math.isqrt(value)
    for divisor in range(3, limit + 1, 2):
        if value % divisor == 0:
            return False
    return True


def _nth_prime_after(start: int, *, count: int) -> int:
    candidate = start
    for _ in range(count):
        candidate += 1
        while not _is_prime(candidate):
            candidate += 1
    return candidate


def compute_ple_head_vocab_sizes(
    text_config: dict, *, ple_layer_index: int
) -> tuple[int, ...]:
    """Compute per-head prime vocab sizes matching Qwen4 / `mlx-lm` / `omlx`."""
    ngram_size = int(text_config.get("ngram_size", 3))
    heads_per_ngram = int(text_config.get("heads_per_ngram", 8))
    base = int(text_config.get("ngram_vocab_size_base", 10_000_000))
    if ngram_size < 2 or heads_per_ngram <= 0 or base < 2:
        raise Qwen4ConvertError(
            f"invalid PLE parameters: ngram_size={ngram_size}, "
            f"heads_per_ngram={heads_per_ngram}, ngram_vocab_size_base={base}"
        )
    ngram_heads = (ngram_size - 1) * heads_per_ngram
    sizes: list[int] = []
    for head_idx in range(ngram_heads):
        global_head = ple_layer_index * ngram_heads + head_idx
        sizes.append(_nth_prime_after(base - 1, count=global_head + 1))
    return tuple(sizes)


def iter_virtual_row_blocks(
    spec: VirtualTensorSpec, *, step_rows: int
) -> Iterator[tuple[int, int, bytes]]:
    """Yield `(global_row_start, rows, payload_bytes)` in bounded chunks of `step_rows`."""
    if step_rows <= 0:
        raise Qwen4ConvertError(f"step_rows must be positive, got {step_rows}")
    if not spec.segments:
        return

    global_row = 0
    buf = bytearray()
    buf_rows = 0

    for seg in spec.segments:
        seg_pos = 0
        while seg_pos < seg.row_count:
            want = min(step_rows - buf_rows, seg.row_count - seg_pos)
            chunk = read_payload_range(
                seg.shard_path,
                seg.header,
                seg.entry,
                seg.byte_offset + seg_pos * seg.row_bytes,
                want * seg.row_bytes,
            )
            if not buf and want == step_rows:
                yield global_row, want, bytes(chunk)
                global_row += want
            else:
                buf.extend(chunk)
                buf_rows += want
                if buf_rows == step_rows:
                    yield global_row, buf_rows, bytes(buf)
                    global_row += buf_rows
                    buf.clear()
                    buf_rows = 0
            seg_pos += want

    if buf_rows > 0:
        yield global_row, buf_rows, bytes(buf)


def expand_qwen4_config_overrides(
    overrides: dict[str, dict[str, int] | bool] | None,
) -> dict[str, dict[str, int] | bool]:
    """Expand Qwen4 per-module overrides with `omlx` / `mlx-vlm` compatibility aliases.

    - Folded `*_hyper_connection.input_mix_weight_down` overrides are mirrored
      onto `*_hyper_connection.block_inject_weight` so `omlx`'s
      `_from_mlx_lm_layout()` split constructs `block_inject_weight` with the
      exact same bit-width/dtype instead of falling back to global base bits.
    - Per-head `ple_embedding.ngram_embedding.{h}` overrides (when present) are
      mirrored onto `ple_embedding.ngram_embedding.shards.{h}` so `omlx`'s
      `ShardedEmbedding` module tree resolves the same bit-width.
    """
    if not overrides:
        return {}
    expanded: dict[str, dict[str, int] | bool] = dict(overrides)
    for key, spec in sorted(overrides.items()):
        hc_prefix = _parse_hc_down_override_key(key)
        if hc_prefix is not None:
            alias = f"{hc_prefix}.block_inject_weight"
            expanded.setdefault(alias, spec)
            continue
        ple_parsed = _parse_ple_head_override_key(key)
        if ple_parsed is not None:
            ple_prefix, head_str = ple_parsed
            alias = f"{ple_prefix}.shards.{head_str}"
            expanded.setdefault(alias, spec)
    return expanded


def is_qwen4_compat_override_alias(
    key: str,
    spec: dict[str, int] | bool,
    primary_overrides: dict[str, dict[str, int] | bool],
) -> bool:
    """Return True when `key` is a valid Qwen4 config alias matching its primary override."""
    if key.endswith(".block_inject_weight"):
        primary = key[: -len(".block_inject_weight")] + ".input_mix_weight_down"
        return primary in primary_overrides and primary_overrides[primary] == spec
    ple_shard = _parse_ple_shard_override_key(key)
    if ple_shard is not None:
        primary = f"{ple_shard[0]}.{ple_shard[1]}"
        return primary in primary_overrides and primary_overrides[primary] == spec
    return False


def check_emitted_tensors(all_tensors: dict) -> list[tuple[str, str, str]]:
    """Reject raw HF Qwen4 tensor keys that should have been sanitized to MLX layout."""
    findings: list[tuple[str, str, str]] = []
    for name, (shard_name, _, _, _) in sorted(all_tensors.items()):
        if (
            name.endswith((".mlp.experts.gate_up_proj", ".mlp.experts.down_proj"))
            or name.endswith(".block_inject_weight.weight")
            or ".ngram_embedding.shard_" in name
        ):
            findings.append(
                (
                    shard_name,
                    name,
                    "raw HF Qwen4 tensor leaked into converted output; "
                    "expected sanitized MLX layout",
                )
            )
    return findings


def discover_qwen4_virtual_sources(
    source_dir: Path,
    weight_map: dict[str, str],
    headers: dict[str, SourceHeader],
    config: dict,
) -> dict[str, VirtualTensorSpec]:
    """Build canonical MLX `VirtualTensorSpec` records for every tensor in a Qwen4 source.

    Handles:
    - Prefix canonicalization (`model.language_model.* -> model.*`,
      `model.visual.* -> vision_tower.*`, `*.mtp.* -> mtp.*`)
    - Zero-centered norm detection & `+1.0` folding flag (excluding `linear_attn.norm`)
    - `conv1d.weight` `[C, 1, K] -> [C, K, 1]` shape normalization
    - Fused `mlp.experts.gate_up_proj` split + `mlp.experts.down_proj` rename
      (and unstacked `mlp.experts.{e}.{proj}.weight` stacking)
    - Hyper-connection `input_mix_weight_down` + `block_inject_weight` merge
    - Streaming PLE `ngram_embedding.shard_{0..N-1}` -> per-head `ngram_embedding.{0..H-1}`
    """
    text_cfg = text_config_of(config)
    fold_norms = source_uses_zero_centered_norms(weight_map.keys())

    # Group raw keys by canonical key.
    canonical_entries: dict[str, tuple[str, str, SourceHeader, HeaderEntry]] = {}
    for raw_key, shard_name in sorted(weight_map.items()):
        canon = canonicalize_qwen4_key(raw_key)
        header = headers[shard_name]
        entry = header.entry(raw_key)
        if canon in canonical_entries:
            prev_raw = canonical_entries[canon][0]
            raise Qwen4ConvertError(
                f"duplicate canonical key '{canon}' from '{prev_raw}' and '{raw_key}'"
            )
        canonical_entries[canon] = (raw_key, shard_name, header, entry)

    specs: dict[str, VirtualTensorSpec] = {}
    consumed: set[str] = set()

    # 1. Hyper-connection merge: `input_mix_weight_down` + `block_inject_weight`.
    hc_lowrank = int(text_cfg.get("hc_lowrank", 256))
    hc_count = int(text_cfg.get("hc_count", 4))
    for canon in sorted(canonical_entries):
        if not canon.endswith(".block_inject_weight.weight"):
            continue
        if canon.startswith("mtp."):
            continue
        down_key = canon[: -len(".block_inject_weight.weight")] + ".input_mix_weight_down.weight"
        if down_key not in canonical_entries:
            raise Qwen4ConvertError(
                f"'{canon}' has no matching '{down_key}' for hyper-connection folding"
            )
        _, down_shard, down_hdr, down_entry = canonical_entries[down_key]
        _, inj_shard, inj_hdr, inj_entry = canonical_entries[canon]
        if down_entry.dtype != inj_entry.dtype:
            raise Qwen4ConvertError(
                f"hyper-connection dtype mismatch: '{down_key}' is '{down_entry.dtype}' "
                f"but '{canon}' is '{inj_entry.dtype}'"
            )
        if len(down_entry.shape) != 2 or len(inj_entry.shape) != 2:
            raise Qwen4ConvertError(
                f"hyper-connection tensors must be 2D: '{down_key}'={list(down_entry.shape)}, "
                f"'{canon}'={list(inj_entry.shape)}"
            )
        if down_entry.shape[1] != inj_entry.shape[1]:
            raise Qwen4ConvertError(
                f"hyper-connection column mismatch: '{down_key}'={list(down_entry.shape)}, "
                f"'{canon}'={list(inj_entry.shape)}"
            )
        if down_entry.shape[0] != hc_lowrank or inj_entry.shape[0] != hc_count:
            raise Qwen4ConvertError(
                f"unexpected hyper-connection rows: '{down_key}'={down_entry.shape[0]} "
                f"(expected {hc_lowrank}), '{canon}'={inj_entry.shape[0]} (expected {hc_count})"
            )
        item_bytes = _DTYPE_ITEM_BYTES.get(down_entry.dtype)
        if item_bytes is None:
            raise Qwen4ConvertError(
                f"unsupported hyper-connection dtype '{down_entry.dtype}' for '{down_key}'"
            )
        row_bytes = down_entry.shape[1] * item_bytes
        merged_rows = down_entry.shape[0] + inj_entry.shape[0]
        specs[down_key] = VirtualTensorSpec(
            name=down_key,
            dtype=down_entry.dtype,
            shape=(merged_rows, down_entry.shape[1]),
            nbytes=down_entry.nbytes + inj_entry.nbytes,
            host_shard=down_shard,
            segments=(
                RowSliceSegment(
                    shard_name=down_shard,
                    shard_path=source_dir / down_shard,
                    header=down_hdr,
                    entry=down_entry,
                    byte_offset=0,
                    row_count=down_entry.shape[0],
                    row_bytes=row_bytes,
                ),
                RowSliceSegment(
                    shard_name=inj_shard,
                    shard_path=source_dir / inj_shard,
                    header=inj_hdr,
                    entry=inj_entry,
                    byte_offset=0,
                    row_count=inj_entry.shape[0],
                    row_bytes=row_bytes,
                ),
            ),
        )
        consumed.add(down_key)
        consumed.add(canon)

    # 2. MoE experts: fused `experts.gate_up_proj` / `experts.down_proj` OR unstacked `experts.{e}.*`.
    unstacked_groups: dict[tuple[int, str], dict[int, tuple[str, str, SourceHeader, HeaderEntry]]] = {}
    for canon, info in sorted(canonical_entries.items()):
        if canon in consumed or canon.startswith("mtp."):
            continue
        _, shard_name, header, entry = info
        if canon.endswith(".mlp.experts.gate_up_proj") or canon.endswith(".mlp.experts.gate_up_proj.weight"):
            base_mlp = canon.split(".mlp.experts.gate_up_proj", 1)[0] + ".mlp"
            if len(entry.shape) != 3:
                raise Qwen4ConvertError(
                    f"'{canon}': expected 3D [E, 2*I, H] fused expert tensor, got {list(entry.shape)}"
                )
            num_experts, two_inter, in_features = entry.shape
            if two_inter % 2 != 0:
                raise Qwen4ConvertError(
                    f"'{canon}': fused gate_up dim {two_inter} must be even"
                )
            item_bytes = _DTYPE_ITEM_BYTES.get(entry.dtype)
            if item_bytes is None:
                raise Qwen4ConvertError(
                    f"'{canon}': unsupported expert dtype '{entry.dtype}'"
                )
            inter = two_inter // 2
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
            consumed.add(canon)
            continue

        if canon.endswith(".mlp.experts.down_proj") or canon.endswith(".mlp.experts.down_proj.weight"):
            base_mlp = canon.split(".mlp.experts.down_proj", 1)[0] + ".mlp"
            if len(entry.shape) != 3:
                raise Qwen4ConvertError(
                    f"'{canon}': expected 3D [E, H, I] down_proj tensor, got {list(entry.shape)}"
                )
            item_bytes = _DTYPE_ITEM_BYTES.get(entry.dtype)
            if item_bytes is None:
                raise Qwen4ConvertError(
                    f"'{canon}': unsupported expert dtype '{entry.dtype}'"
                )
            down_key = f"{base_mlp}.switch_mlp.down_proj.weight"
            num_experts, out_f, in_f = entry.shape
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
            consumed.add(canon)
            continue

        parsed_exp = _parse_unstacked_expert_key(canon)
        if parsed_exp is not None:
            layer_idx, expert_idx, proj = parsed_exp
            unstacked_groups.setdefault((layer_idx, proj), {})[expert_idx] = (
                canon,
                shard_name,
                header,
                entry,
            )
            consumed.add(canon)

    if unstacked_groups:
        expected_experts = int(text_cfg["num_experts"])
        for (layer_idx, proj), by_eid in sorted(unstacked_groups.items()):
            missing = [e for e in range(expected_experts) if e not in by_eid]
            if missing:
                raise Qwen4ConvertError(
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
                    raise Qwen4ConvertError(
                        f"'{ekey}': expected 2D expert weight, got {list(entry.shape)}"
                    )
                if common_dtype is None:
                    common_dtype = entry.dtype
                    common_shape = (entry.shape[0], entry.shape[1])
                elif entry.dtype != common_dtype or entry.shape != common_shape:
                    raise Qwen4ConvertError(
                        f"'{ekey}': dtype/shape mismatch against expert 0"
                    )
                item_bytes = _DTYPE_ITEM_BYTES.get(entry.dtype)
                if item_bytes is None:
                    raise Qwen4ConvertError(f"'{ekey}': unsupported dtype '{entry.dtype}'")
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

    # 3. PLE sharded flat `ngram_embedding.shard_{i}` / `shards.{i}` -> per-head `ngram_embedding.{h}`.
    ple_layer_ids = [int(lid) for lid in (text_cfg.get("ple_layer_ids") or ())]
    ple_index_by_layer = {lid - 1: idx for idx, lid in enumerate(ple_layer_ids)}
    ple_shards_by_layer: dict[tuple[int, str], dict[int, tuple[str, str, SourceHeader, HeaderEntry]]] = {}
    for canon, info in sorted(canonical_entries.items()):
        if canon in consumed or canon.startswith("mtp."):
            continue
        parsed_ple = _parse_ngram_shard_key(canon)
        if parsed_ple is not None:
            prefix, layer_idx, part_idx = parsed_ple
            _, shard_name, header, entry = info
            ple_shards_by_layer.setdefault((layer_idx, prefix), {})[part_idx] = (
                canon,
                shard_name,
                header,
                entry,
            )
            consumed.add(canon)

    for (layer_idx, prefix), parts in sorted(ple_shards_by_layer.items()):
        if layer_idx not in ple_index_by_layer:
            raise Qwen4ConvertError(
                f"layer {layer_idx} holds PLE ngram_embedding shards but "
                f"text_config.ple_layer_ids={ple_layer_ids} does not include {layer_idx + 1}"
            )
        ple_layer_index = ple_index_by_layer[layer_idx]
        head_sizes = compute_ple_head_vocab_sizes(text_cfg, ple_layer_index=ple_layer_index)

        # Verify against checkpoint's `ngram_heads_vocab_sizes` constant when present.
        const_key = f"model.layers.{layer_idx}.ple.ple_embedding.ngram_heads_vocab_sizes"
        if const_key in canonical_entries:
            _, c_shard, c_hdr, c_entry = canonical_entries[const_key]
            if c_entry.dtype == "I64" and len(c_entry.shape) == 1:
                raw_sizes = read_payload(source_dir / c_shard, c_hdr, c_entry)
                ckpt_sizes = struct.unpack(f"<{c_entry.shape[0]}q", raw_sizes)
                if tuple(ckpt_sizes) != head_sizes:
                    raise Qwen4ConvertError(
                        f"'{const_key}': checkpoint head vocab sizes {list(ckpt_sizes)} "
                        f"disagree with config-derived sizes {list(head_sizes)}"
                    )

        part_count = len(parts)
        missing_parts = [i for i in range(part_count) if i not in parts]
        if missing_parts:
            raise Qwen4ConvertError(
                f"layer {layer_idx} PLE: missing shard index {missing_parts[0]} "
                f"(found {part_count} shard(s))"
            )

        # Build cumulative global row spans across all flat shards.
        spans: list[tuple[int, int, str, SourceHeader, HeaderEntry]] = []
        common_dtype: str | None = None
        head_dim: int | None = None
        cursor = 0
        for part_idx in range(part_count):
            pkey, s_name, hdr, entry = parts[part_idx]
            if len(entry.shape) != 2:
                raise Qwen4ConvertError(
                    f"'{pkey}': expected 2D PLE shard, got {list(entry.shape)}"
                )
            if common_dtype is None:
                common_dtype = entry.dtype
                head_dim = entry.shape[1]
            elif entry.dtype != common_dtype or entry.shape[1] != head_dim:
                raise Qwen4ConvertError(
                    f"'{pkey}': dtype/width mismatch against PLE shard 0"
                )
            rows = entry.shape[0]
            spans.append((cursor, cursor + rows, s_name, hdr, entry))
            cursor += rows

        assert common_dtype is not None and head_dim is not None
        item_bytes = _DTYPE_ITEM_BYTES.get(common_dtype)
        if item_bytes is None:
            raise Qwen4ConvertError(
                f"layer {layer_idx} PLE: unsupported shard dtype '{common_dtype}'"
            )
        total_needed = sum(head_sizes)
        if cursor < total_needed:
            raise Qwen4ConvertError(
                f"layer {layer_idx} PLE: source shards provide {cursor} rows, "
                f"fewer than required {total_needed} rows across {len(head_sizes)} heads"
            )

        row_bytes = head_dim * item_bytes
        head_start = 0
        span_idx = 0
        for h_idx, h_size in enumerate(head_sizes):
            head_end = head_start + h_size
            while span_idx < len(spans) and spans[span_idx][1] <= head_start:
                span_idx += 1
            head_segs: list[RowSliceSegment] = []
            k = span_idx
            while k < len(spans) and spans[k][0] < head_end:
                s_start, s_end, s_name, hdr, entry = spans[k]
                ov_start = max(head_start, s_start)
                ov_end = min(head_end, s_end)
                if ov_end > ov_start:
                    local_row = ov_start - s_start
                    local_count = ov_end - ov_start
                    head_segs.append(
                        RowSliceSegment(
                            shard_name=s_name,
                            shard_path=source_dir / s_name,
                            header=hdr,
                            entry=entry,
                            byte_offset=local_row * row_bytes,
                            row_count=local_count,
                            row_bytes=row_bytes,
                        )
                    )
                k += 1
            assert head_segs
            head_key = f"{prefix}.{h_idx}.weight"
            specs[head_key] = VirtualTensorSpec(
                name=head_key,
                dtype=common_dtype,
                shape=(h_size, head_dim),
                nbytes=h_size * row_bytes,
                host_shard=head_segs[0].shard_name,
                segments=tuple(head_segs),
            )
            head_start = head_end

    # 4. Remaining 1:1 tensors (renamed, norm-folded, and/or conv1d-transposed).
    for canon, (_, shard_name, header, entry) in sorted(canonical_entries.items()):
        if canon in consumed:
            continue
        out_shape = entry.shape
        transposed = should_transpose_conv1d(canon, entry.shape)
        if transposed is not None:
            out_shape = transposed
        should_fold = (
            fold_norms
            and not canon.startswith(("mtp.", "vision_tower."))
            and is_qwen4_zero_centered_norm(canon)
        )
        # Compute row geometry for 2D/3D tensors; 1D/0D/other copy as one segment.
        if len(entry.shape) >= 2 and entry.dtype in _DTYPE_ITEM_BYTES:
            leading_rows = 1
            for d in entry.shape[:-1]:
                leading_rows *= d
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
        specs[canon] = VirtualTensorSpec(
            name=canon,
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
    """Discover virtual canonical MLX sources for Qwen4 checkpoints."""
    del error_cls
    return DiscoveredSources(
        virtual_tensors=discover_qwen4_virtual_sources(
            source, weight_map, headers, config
        )
    )


ADAPTER = ModelAdapter(
    name="qwen4",
    model_type=QWEN4_MODEL_TYPE,
    model_types=(QWEN4_MODEL_TYPE, QWEN4_TEXT_MODEL_TYPE),
    architectures=(QWEN4_ARCHITECTURE, QWEN4_TEXT_ONLY_ARCHITECTURE),
    crate_path=QWEN4_CRATE_PATH,
    manifest_path=QWEN4_MANIFEST_PATH,
    quantized_classes=QWEN4_QUANTIZED_CLASSES,
    allows_manifest_exclude=True,
    build_dynamic_preset_rules=build_dynamic_preset_rules,
    build_preserve_sensitive_rules=build_preserve_sensitive_rules,
    validate_config=validate_qwen4_config,
    build_profile=build_qwen4_profile,
    runtime_files_for_config=runtime_files_for_config,
    runtime_files_for_source=runtime_files_for_source,
    postprocess_runtime_files=postprocess_qwen4_runtime_files,
    supports_hadamard=False,
    supports_awq=False,
    supports_mtp=False,
    mtp_unsupported_reason=f"dropped ({QWEN4_MODEL_TYPE} excludes mtp.*)",
    discover_sources=discover_sources,
    expand_config_overrides=expand_qwen4_config_overrides,
    override_mismatch_message=(
        "config.json per-module overrides disagree with index.json "
        "(or are missing Qwen4 block_inject_weight / PLE shard aliases)"
    ),
    check_emitted_tensors=check_emitted_tensors,
    card_preserved_items=(
        "MoE routers (`mlp.gate`)",
        "`A_log`",
        "`dt_bias`",
        "`conv1d`",
    ),
    include_mlx_framework_tag=True,
)
